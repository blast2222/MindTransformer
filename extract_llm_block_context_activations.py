"""西本先生の与え方に合わせ、トークンの state を重ならないブロックで 1 回ずつ作ってから窓平均の特徴を作る。

extract_llm_context_window_activations.py は fMRI の窓 (stride 2 s で重なる) ごとに文脈を付けて forward し直すので、
同じトークンが窓ごとに別の state を持つ。ここでは次の 2 段にする (親リポジトリの ADR-0060 の Notes)。

1. run の全文のトークン列を N トークンずつの重ならないブロックに切り、各ブロックの直前 N トークンを文脈として
   足した系列 (tokenizer の既定の先頭トークン + 文脈 N + 抽出 N) を forward し、抽出側 N トークンの state だけを取る。
   run の最初のブロックは文脈なし (先頭トークン + 抽出 N) で、位置 0 から普通に forward したものになる。
   各トークンの state は 1 つに決まる。
2. その state を、window_avg_pool_activations.py と同じ窓 (既定 10 s、stride 2 s) で、窓に onset が入る単語ごとに
   平均し、さらに窓内で平均する。

q/k-with-rope は forward で取った回転前の q / k (Qwen3 は q_norm / k_norm の後) を、forward のときの位置
(系列の先頭 = 0 から連続した番号) で float64 で回す。つまり抽出側のトークンは位置 N+1 .. 2N (先頭トークンの分 1 ずれる)、
最初のブロックだけ 1 .. N になる。モデル本体が掛ける RoPE と同じである。

単語とトークンの対応: run の全文を 1 回だけトークン化し (特殊トークンなし)、その offset で各トークンを、文字の開始位置が
直前に来る単語に割り当てる (extract_llm_context_window_activations.py の assign_tokens と同じ規則。元の抽出器が
「次の単語の先頭トークンまで」を前の単語に含めるのと同じ)。ブロックの系列は全文のトークン列を切り出して作るので、
部分文字列をトークン化し直すことによるずれは無い。トークンを持たない単語は直前の単語のベクトルで埋める。

N が run のトークン数以上なら run 全体を 1 回 forward したものになり、2048 トークンの区切りが無い run では
元の抽出 (モデルキー <model_key>) と同じ値になる (確認用)。

最初のブロック (前に文脈が無いトークン 0 .. N-1) の扱いは --first_block で選ぶ。既定の extract のままだと、
run の冒頭 N トークンだけ位置が 1 .. N と時刻とともに増え、run 冒頭の BOLD の大きな変化と揃ってしまう
(親リポジトリの research メモ icml_lpp_rope_position_controls.md)。
- extract: 文脈なしで位置 1 .. N のまま抽出する (既定。モデルキー <model_key>-blk<N>)
- drop: 最初のブロックは抽出しない (西本先生の図のとおり、最初の N トークンは文脈にだけ使う)。そのトークンを
  1 つでも含む単語が窓に入る窓は作らない (モデルキー <model_key>-blk<N>-drop1st)。全 state を書く
- shift: forward は extract と同じで、最初のブロックの q/k-with-rope だけを位置 N+1 .. 2N (他のブロックの抽出側と
  同じ範囲) で回す。RoPE は相対位置しか attention に効かないので、位置を N ずらして forward したのと同じである。
  q/k-with-rope だけを書き、他の state は <model_key>-blk<N> の npz への symlink で埋める
  (モデルキー <model_key>-blk<N>-shift1st)。窓の集合は extract と同じ

使い方 (cwd=external/MindTransformer、GPU):
  python extract_llm_block_context_activations.py --config config_lpp_llama.yaml \
      --model meta-llama/Llama-3.2-1B-Instruct --model_key llama-3.2-1b --series_prefix llama \
      --block_tokens 64 128 256 512 1024 --out_root /gpudata/ssd1/h-sato/fmri2music-alt/data/speech/speech-emb
  (Qwen3 は --prefix_token "<|im_start|>" を足す。理由は extract_llm_context_window_activations.py と同じ)

出力: <out_root>/<model_key>-blk<N>/lpp_en-emb-window10s-stride2s-<model_key>-blk<N>-avg-<series>.npz
keys / vecs は window_avg_pool_activations.py の出力と同じ形。
"""
import argparse
import os

import joblib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_utils import load_config
from extract_llm_activations import ActivationExtractor, clear_cuda_cache
from extract_llm_context_window_activations import (
    PLAIN_STATES, ROPE_FROM, assign_tokens, load_run_text, word_char_spans,
)
from window_avg_pool_activations import (
    ACT_DIR, STATE_RENAME, link_unchanged_series, load_rope_geometry, make_windows, rotate_heads,
)

OUT_STATES = list(PLAIN_STATES) + list(ROPE_FROM)


def make_blocks(n_tokens, block):
    """(文脈の開始, 抽出の開始, 抽出の終わり) のリスト。全文のトークン番号 (特殊トークンを除く) で数える。"""
    return [(max(0, start - block), start, min(start + block, n_tokens)) for start in range(0, n_tokens, block)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--series_prefix", required=True)
    parser.add_argument("--block_tokens", type=int, nargs="+", required=True,
                        help="ブロックの大きさ N (文脈 N トークン + 抽出 N トークン、移動幅 N)")
    parser.add_argument("--window_s", type=float, default=10.0)
    parser.add_argument("--stride_s", type=float, default=2.0)
    parser.add_argument("--max_batch_tokens", type=int, default=8192)
    parser.add_argument("--runs", type=int, nargs="*", default=None, help="確認用: 対象 run (1 始まり)")
    parser.add_argument("--prefix_token", default=None,
                        help="系列の先頭に足す特殊トークン (Qwen3 は <|im_start|>)。"
                             "extract_llm_context_window_activations.py と同じ")
    parser.add_argument("--first_block", choices=("extract", "drop", "shift"), default="extract",
                        help="最初のブロック (文脈の無いトークン 0 .. N-1) の扱い。extract = 位置 1 .. N で抽出 (既定)、"
                             "drop = 抽出せず、そのトークンを含む窓を作らない、shift = q/k-with-rope だけ位置を N ずらして回す")
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()
    out_states = list(ROPE_FROM) if args.first_block == "shift" else OUT_STATES

    config = load_config(args.config)
    max_tokens = config["text_processing"]["processing"]["max_tokens"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 系列の先頭に置くトークン: tokenizer の既定 (Llama は BOS) + --prefix_token。どの単語にも割り当てない
    head_ids = list(tokenizer("")["input_ids"])
    if args.prefix_token is not None:
        prefix_id = tokenizer.convert_tokens_to_ids(args.prefix_token)
        if prefix_id is None or prefix_id == tokenizer.unk_token_id:
            raise ValueError(f"--prefix_token {args.prefix_token} は tokenizer の語彙に無い")
        head_ids.append(int(prefix_id))
    n_head = len(head_ids)
    print(f"head tokens: {tokenizer.convert_ids_to_tokens(head_ids)}")

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto",
                                                 low_cpu_mem_usage=True)
    model_type = next(m["type"] for m in config["models"] if m["name"] == args.model)
    extractor = ActivationExtractor(model, model_type, [], -1)
    # FFN の gate / up は出力しないので hook を付けない
    family = extractor.arch_maps[extractor.model_family]
    extractor.arch_maps[extractor.model_family] = {k: v for k, v in family.items() if k not in ("gate_proj", "up_proj")}
    n_layers = extractor.get_num_layers()
    geometry = load_rope_geometry(args.model)
    print(f"layers={n_layers}, RoPE heads={geometry['n_heads']}, head_dim={geometry['head_dim']}")

    oo = joblib.load(os.path.join(ACT_DIR, "onsets_offsets_lpp_en.gz"))
    runs = args.runs or list(range(1, len(oo) + 1))
    fmt = lambda x: f"{x:g}".replace(".", "_")  # noqa: E731
    win_label = f"window{fmt(args.window_s)}s-stride{fmt(args.stride_s)}s"

    for block in args.block_tokens:
        key = f"{args.model_key}-blk{block}" + {"extract": "", "drop": "-drop1st", "shift": "-shift1st"}[args.first_block]
        out_dir = os.path.join(args.out_root, key)
        os.makedirs(out_dir, exist_ok=True)
        accum = {}  # (series state, layer) -> list of vectors (窓順)
        win_keys = []
        for run_1 in runs:
            onsets = np.asarray(oo[run_1 - 1][0], dtype=float)
            duration = float(np.asarray(oo[run_1 - 1][1]).max())
            text = load_run_text(config, run_1)
            spans = word_char_spans(tokenizer, text, args.model, run_1, max_tokens)
            if len(spans) != len(onsets):
                raise ValueError(f"run{run_1}: 単語数 {len(spans)} != onsets {len(onsets)}")
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            ids = list(enc["input_ids"])
            n_tokens = len(ids)
            word_starts = [(spans[w][0], w) for w in range(len(spans)) if spans[w] is not None]
            assignment = assign_tokens(list(enc["offset_mapping"]), word_starts)

            # 1. ブロックごとに forward し、抽出側のトークンの state を run の配列に書く
            token_states = {}  # (state, layer) -> (n_tokens, dim) float32
            filled = np.zeros(n_tokens, dtype=bool)
            blocks = make_blocks(n_tokens, block)
            if args.first_block == "drop":
                blocks = blocks[1:]
                filled[:block] = True  # 抽出しないトークン (窓の側で除く)

            def flush(batch):
                seqs = [head_ids + ids[c0:e1] for c0, _s, e1 in batch]
                lengths = [len(s) for s in seqs]
                width = max(lengths)
                inp = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for b, s in enumerate(seqs):
                    inp[b, :lengths[b]] = torch.tensor(s)
                    mask[b, :lengths[b]] = 1
                pos = mask.cumsum(-1) - 1
                pos.masked_fill_(mask == 0, 1)
                extractor.clear()
                extractor.start()
                with torch.no_grad():
                    model(inp.to(model.device), attention_mask=mask.to(model.device), position_ids=pos.to(model.device))
                extractor.stop()
                acts = extractor.activations
                for b, (c0, s0, e1) in enumerate(batch):
                    rows = np.arange(n_head + (s0 - c0), n_head + (e1 - c0))  # 系列内の抽出側の行 = forward の位置
                    # shift では最初のブロックの回転位置を N ずらし、他のブロックの抽出側と同じ N+1 .. 2N にする
                    rot = rows + (block if (args.first_block == "shift" and s0 == 0) else 0)
                    for state in out_states:
                        source = ROPE_FROM.get(state, state)
                        for layer in range(n_layers):
                            tokens = acts[source][layer][b].numpy()[rows]
                            if state in ROPE_FROM:
                                tokens = rotate_heads(tokens, rot, geometry["inv_freq"],
                                                      geometry["n_heads"][state], geometry["head_dim"])
                            arr = token_states.get((state, layer))
                            if arr is None:
                                arr = token_states[(state, layer)] = np.zeros((n_tokens, tokens.shape[-1]), np.float32)
                            arr[s0:e1] = tokens
                    filled[s0:e1] = True
                extractor.clear()
                clear_cuda_cache()

            batch, budget = [], 0
            for blk in blocks:
                n = n_head + blk[2] - blk[0]
                if batch and budget + n > args.max_batch_tokens:
                    flush(batch)
                    batch, budget = [], 0
                batch.append(blk)
                budget += n
            if batch:
                flush(batch)
            if not filled.all():
                raise RuntimeError(f"run{run_1}: state の無いトークンがある")

            # 2. 窓平均: 窓に onset が入る単語 (トークンの無い単語は直前の単語) の、単語ごとのトークン平均を窓内で平均する
            prev_with_tok, last = [], None
            for w in range(len(spans)):
                if w in assignment:
                    last = w
                prev_with_tok.append(last)
            windows = make_windows(duration, args.window_s, args.stride_s)
            win_sources = []
            n_dropped = 0
            for ws, we in windows:
                in_window = np.flatnonzero((onsets >= ws) & (onsets < we))
                if len(in_window) == 0:
                    continue  # 単語が無い窓は window_avg_pool_activations.py と同じく作らない
                sources = [prev_with_tok[w] for w in in_window if prev_with_tok[w] is not None]
                if not sources:
                    raise ValueError(f"run{run_1} 窓 {ws}-{we}: トークンを持つ単語が無い")
                if args.first_block == "drop" and min(min(assignment[w]) for w in sources) < block:
                    n_dropped += 1
                    continue  # 抽出しなかった最初のブロックのトークンを含む窓は作らない
                win_sources.append(sources)
                win_keys.append(f"lppEN_run{run_1}_{ws:.2f}_{we:.2f}")
            used = sorted({w for s in win_sources for w in s})
            for (state, layer), arr in token_states.items():
                word_vecs = {w: arr[assignment[w]].mean(axis=0) for w in used}
                target = accum.setdefault((STATE_RENAME[state], layer), [])
                for sources in win_sources:
                    target.append(np.mean([word_vecs[w] for w in sources], axis=0).astype(np.float32))
            print(f"  {key} run{run_1}: tokens={n_tokens}, blocks={len(blocks)}, windows={len(win_sources)}"
                  f" (dropped {n_dropped})", flush=True)
        for (state, layer), vecs in accum.items():
            series = f"{args.series_prefix}-layer{layer}-{state}"
            np.savez(os.path.join(out_dir, f"lpp_en-emb-{win_label}-{key}-avg-{series}.npz"),
                     keys=np.array(win_keys, dtype=object), vecs=np.stack(vecs, axis=0))
        print(f"saved {len(accum)} npz to {out_dir} (windows={len(win_keys)})", flush=True)
        if args.first_block == "shift":
            link_unchanged_series(f"{args.model_key}-blk{block}", key, win_label, args.out_root,
                                  [STATE_RENAME[s] for s in ROPE_FROM])


if __name__ == "__main__":
    main()
