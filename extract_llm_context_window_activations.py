"""窓ごとに、窓の k 秒手前から窓の終わりまでの書き起こしだけを文脈として LLM に通し、窓平均の特徴を直接作る。

extract_llm_activations.py は run の全文を 2048 トークンずつ forward するので、各単語は run 先頭からの長い文脈を
持つ。ここでは文脈の長さだけを変えた条件を作る (親リポジトリの ADR-0059 / plan の「文脈の長さ」)。

- 10 s 窓 (stride 2 s、window_avg_pool_activations.py と同じ窓の集合) ごとに、onset が [ws - k, we) に入る単語の
  書き起こし (元のテキストの部分文字列、句読点込み) を tokenizer の既定 (Llama は BOS 付き) で 1 本の系列にして forward する。
  run の先頭より前には文脈を延ばさない。
- 窓の単語 (onset が [ws, we)) のトークンの state を単語ごとに平均し、さらに窓内で平均する。
- q/k-with-rope は forward で取った回転前の q / k (Qwen3 は q_norm / k_norm の後) を、
  「窓の先頭トークンからの位置」で float64 で回してから平均する (window_avg_pool_activations.py の
  --rope_position_mode window と同じ規則で、時計を含まない)。RoPE は linear の後に掛かるので、
  他の state は位置の起点によらない。
- --rope_position_mode sequence では、q/k-with-rope を forward のときの位置 (系列の先頭 = 0 から連続した番号、
  つまり文脈の先頭からの位置) のまま回す (西本先生のスライディング窓と同じ与え方)。他の state は window と
  同じなので出力せず、--link_base_model_key の同じ k のディレクトリの npz への相対 symlink で埋める。

--window_position_permutation (window のときだけ) は、窓内の位置 j (窓の先頭 = 0) の並びを並べ替えてから回す
(親リポジトリの research の「窓内位置のシャッフル」の実験)。回転前の q / k と、窓で使う回転角の集合 {0, ..., n-1} は変えず、
トークンと回転角の対応だけを変える。n は窓の平均に使うトークンの数。
- fixed: 0..255 の固定の並べ替え P (--permutation_seed) を 1 つ決め、窓の n 個のトークンには P の先頭 n 個を大小順で
  0..n-1 に振り直したものを、窓内の位置の順に割り当てる (どの窓でも相対的な並び方が同じ)。モデルキーは -jfix
- random: 窓ごとに 0..n-1 の別の並べ替えを割り当てる (seed は --permutation_seed と run と窓の番号から決める)。
  モデルキーは -jrand
どちらも q/k-with-rope だけを書き、他の state は --link_base_model_key の同じ k の npz への相対 symlink で埋める。

単語とトークンの対応: extract_llm_activations.py --positions_only が書いた *_word_positions.gz の単語ごとのトークンと、
run 全文を同じ設定でトークン化し直した offset から、各単語の文字の範囲を作る (input_ids の一致を確かめる)。
部分文字列をトークン化し直した各トークンは、文字の開始位置が直前に来る単語に割り当てる (元の抽出器が
「次の単語の先頭トークンまで」を前の単語に含めるのと同じ)。トークンを持たない単語は、元の抽出器と同じく
直前の単語のベクトルで埋める。

BOS を付けないモデル (Qwen3) では系列の先頭トークンが attention sink になり、中間層の残差の流れに極端な値を持つ。
文脈 0 s ではそれが窓の単語になって窓平均を壊すので、--prefix_token で Llama の BOS と同じ役の特殊トークンを先頭に置く
(Qwen3 は <|im_start|>。<|endoftext|> は文書の区切りとして直後のトークンも sink にするので使わない)。

--context_seconds -1 は「run の先頭から窓の終わりまで」で、因果的な attention なので元の run 全体の forward と
同じ値になる (2048 トークンの区切りが無い run なら)。実装の確認用。

使い方 (cwd=external/MindTransformer、GPU):
  python extract_llm_context_window_activations.py --config config_lpp_llama.yaml \
      --model meta-llama/Llama-3.2-1B-Instruct --model_key llama-3.2-1b --series_prefix llama \
      --context_seconds 0 10 30 120 --out_root /gpudata/ssd1/h-sato/fmri2music-alt/data/speech/speech-emb
  (Qwen3: --config config_lpp_qwen.yaml --model Qwen/Qwen3-1.7B --model_key qwen3-1.7b --series_prefix qwen
   --prefix_token "<|im_start|>"、環境は mindtransformer-qwen3)

出力: <out_root>/<model_key>-ctx<k>s/lpp_en-emb-window10s-stride2s-<model_key>-ctx<k>s-avg-<series>.npz
(k = -1 は -ctxfull)。keys / vecs は window_avg_pool_activations.py の出力と同じ形。
--rope_position_mode sequence のモデルキーは <model_key>-ctx<k>s-seqpos。
"""
import argparse
import bisect
import os
import zipfile

import joblib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_utils import load_config
from extract_llm_activations import ActivationExtractor, clear_cuda_cache
from window_avg_pool_activations import (
    ACT_DIR, STATE_RENAME, link_unchanged_series, load_rope_geometry, make_windows, rotate_heads, sanitize_model,
)

# 窓平均に出す state (q/k-with-rope は回転前の q / k から自前で回す)
PLAIN_STATES = [s for s in STATE_RENAME if s not in ("per_head_q_rope", "per_head_k_rope")]
ROPE_FROM = {"per_head_q_rope": "per_head_q", "per_head_k_rope": "per_head_k"}


def context_label(seconds):
    return "ctxfull" if seconds < 0 else f"ctx{seconds:g}s".replace(".", "_")


def load_run_text(config, run_1):
    lang = config["experiment"]["language"].lower()
    tp = config["text_processing"]
    zip_path = os.path.join(config["paths"]["home_folder"], tp["text_zip"])
    with zipfile.ZipFile(zip_path) as archive:
        raw = archive.read(os.path.join(f"lpp_{lang}_text", f"text_{lang}_run{run_1}.txt"),
                           pwd=tp["text_archive_password"].encode("utf-8"))
    return raw.decode("utf8").replace("\n", " ")


def word_char_spans(tokenizer, text, model_name, run_1, max_tokens):
    """単語ごとの (文字の開始, 終了)。トークンを持たない単語は None。"""
    data = joblib.load(os.path.join(ACT_DIR, f"{sanitize_model(model_name)}_lpp_en_run-run-{run_1}_word_positions.gz"))
    enc = tokenizer(text, return_tensors="np", return_offsets_mapping=True, truncation=True, padding=True,
                    max_length=max_tokens, return_overflowing_tokens=True, stride=int(data["overflow_stride"]))
    if not np.array_equal(enc["input_ids"], data["input_ids"]):
        raise ValueError(f"run{run_1}: トークン化を再現できない (input_ids が word_positions と違う)")
    offsets = enc["offset_mapping"]
    spans = []
    for tok in data["word_tokens"]:
        if len(tok) == 0:
            spans.append(None)
            continue
        se = offsets[tok[:, 0], tok[:, 1]]
        spans.append((int(se[:, 0].min()), int(se[:, 1].max())))
    return spans


def build_contexts(text, spans, onsets, windows, seconds):
    """窓ごとの文脈 (部分文字列と、単語の範囲) を作る。"""
    contexts = []
    for win_index, (ws, we) in enumerate(windows):
        in_window = np.flatnonzero((onsets >= ws) & (onsets < we))
        if len(in_window) == 0:
            continue  # 単語が無い窓は window_avg_pool_activations.py と同じく作らない
        lo = 0.0 if seconds < 0 else max(0.0, ws - seconds)
        in_context = np.flatnonzero((onsets >= lo) & (onsets < we))
        with_span = [w for w in in_context if spans[w] is not None]
        window_with_span = [w for w in in_window if spans[w] is not None]
        if not window_with_span:
            raise ValueError(f"窓 {ws}-{we}: トークンを持つ単語が無い")
        char_start = spans[with_span[0]][0]
        char_end = spans[window_with_span[-1]][1]
        contexts.append({
            "win_index": win_index, "ws": ws, "we": we,
            "text": text[char_start:char_end],
            "context_words": list(in_context), "window_words": list(in_window),
            # 部分文字列の中での各単語の先頭文字 (トークンを持つ単語だけ)
            "word_starts": [(spans[w][0] - char_start, w) for w in with_span],
        })
    return contexts


def assign_tokens(offsets, word_starts):
    """部分文字列のトークンを単語に割り当てる: {単語: [トークン番号]}。特殊トークン (offset が空) は除く。"""
    starts = [s for s, _ in word_starts]
    assignment = {}
    for t, (s, e) in enumerate(offsets):
        if s == e:
            continue
        k = bisect.bisect_right(starts, s) - 1
        if k < 0:
            continue
        assignment.setdefault(word_starts[k][1], []).append(t)
    return assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--series_prefix", required=True)
    parser.add_argument("--context_seconds", type=float, nargs="+", required=True,
                        help="窓の手前に足す文脈の秒数。-1 は run の先頭から (確認用)")
    parser.add_argument("--window_s", type=float, default=10.0)
    parser.add_argument("--stride_s", type=float, default=2.0)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--runs", type=int, nargs="*", default=None, help="確認用: 対象 run (1 始まり)")
    parser.add_argument("--prefix_token", default=None,
                        help="系列の先頭に足す特殊トークン (Qwen3 は <|im_start|>)。BOS を付けないモデルでは"
                             "系列の先頭トークンが attention sink になり極端な値を持つので、それが窓の単語にならないよう"
                             "Llama の BOS と同じ役のトークンを置く。単語には割り当てない。Qwen3 の <|endoftext|> は"
                             "直後のトークンも sink にするので使わない")
    parser.add_argument("--rope_position_mode", choices=("window", "sequence"), default="window",
                        help="q/k-with-rope の回転位置。window = 窓の先頭トークンからの位置 (既定、従来と同一)、"
                             "sequence = forward した系列の先頭 (文脈の先頭) から連続した位置のまま。"
                             "sequence では q/k-with-rope だけを書き、他の state は --link_base_model_key の npz に link する")
    parser.add_argument("--window_position_permutation", choices=("none", "fixed", "random"), default="none",
                        help="window のときの窓内の位置 j の並べ替え。fixed = 全窓で同じ相対的な並べ替え、"
                             "random = 窓ごとに別の並べ替え。q/k-with-rope だけを書き、他は --link_base_model_key に link する")
    parser.add_argument("--permutation_seed", type=int, default=0)
    parser.add_argument("--link_base_model_key", default=None,
                        help="sequence で他の state の npz を借りる元のモデルキー (例 llama-3.2-1b。"
                             "k ごとに <これ>-ctx<k>s を見る)")
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()
    sequence_mode = args.rope_position_mode == "sequence"
    permute = args.window_position_permutation
    if permute != "none" and sequence_mode:
        raise SystemExit("--window_position_permutation は --rope_position_mode window のときだけ使える")
    rope_only = sequence_mode or permute != "none"
    if rope_only and args.link_base_model_key is None:
        raise SystemExit("--rope_position_mode sequence / --window_position_permutation には --link_base_model_key が要る")
    out_states = list(ROPE_FROM) if rope_only else list(PLAIN_STATES) + list(ROPE_FROM)
    fixed_permutation = np.random.default_rng(args.permutation_seed).permutation(256)

    config = load_config(args.config)
    max_tokens = config["text_processing"]["processing"]["max_tokens"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prefix_ids = []
    if args.prefix_token is not None:
        prefix_id = tokenizer.convert_tokens_to_ids(args.prefix_token)
        if prefix_id is None or prefix_id == tokenizer.unk_token_id:
            raise ValueError(f"--prefix_token {args.prefix_token} は tokenizer の語彙に無い")
        prefix_ids = [int(prefix_id)]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto",
                                                 low_cpu_mem_usage=True)
    model_type = next(m["type"] for m in config["models"] if m["name"] == args.model)
    extractor = ActivationExtractor(model, model_type, [], -1)
    # FFN の gate / up は出力しないので hook を付けない (8192 次元 x 2 を CPU に溜めないため)
    family = extractor.arch_maps[extractor.model_family]
    extractor.arch_maps[extractor.model_family] = {k: v for k, v in family.items() if k not in ("gate_proj", "up_proj")}
    n_layers = extractor.get_num_layers()
    geometry = load_rope_geometry(args.model)
    print(f"layers={n_layers}, RoPE heads={geometry['n_heads']}, head_dim={geometry['head_dim']}")

    oo = joblib.load(os.path.join(ACT_DIR, "onsets_offsets_lpp_en.gz"))
    runs = args.runs or list(range(1, len(oo) + 1))
    fmt = lambda x: f"{x:g}".replace(".", "_")  # noqa: E731
    win_label = f"window{fmt(args.window_s)}s-stride{fmt(args.stride_s)}s"

    for seconds in args.context_seconds:
        key = (f"{args.model_key}-{context_label(seconds)}" + ("-seqpos" if sequence_mode else "")
               + {"none": "", "fixed": "-jfix", "random": "-jrand"}[permute])
        out_dir = os.path.join(args.out_root, key)
        os.makedirs(out_dir, exist_ok=True)
        accum = {}  # (series state, layer) -> list of vectors (窓順)
        win_keys = []
        n_tokens_total = 0
        for run_1 in runs:
            onsets = np.asarray(oo[run_1 - 1][0], dtype=float)
            duration = float(np.asarray(oo[run_1 - 1][1]).max())
            text = load_run_text(config, run_1)
            spans = word_char_spans(tokenizer, text, args.model, run_1, max_tokens)
            if len(spans) != len(onsets):
                raise ValueError(f"run{run_1}: 単語数 {len(spans)} != onsets {len(onsets)}")
            windows = make_windows(duration, args.window_s, args.stride_s)
            contexts = build_contexts(text, spans, onsets, windows, seconds)
            for ctx in contexts:
                enc = tokenizer(ctx["text"], return_offsets_mapping=True)
                # 先頭に置く特殊トークンは offset を空にして、どの単語にも割り当てない
                ctx["input_ids"] = prefix_ids + list(enc["input_ids"])
                offsets = [(0, 0)] * len(prefix_ids) + list(enc["offset_mapping"])
                ctx["assignment"] = assign_tokens(offsets, ctx["word_starts"])
            # 長さ順にまとめて batch にする (結果は win_index で元の窓順に戻す)
            order = sorted(range(len(contexts)), key=lambda i: len(contexts[i]["input_ids"]))
            results = {}
            batch = []

            def flush(batch):
                lengths = [len(contexts[i]["input_ids"]) for i in batch]
                width = max(lengths)
                ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for b, i in enumerate(batch):
                    ids[b, :lengths[b]] = torch.tensor(contexts[i]["input_ids"])
                    mask[b, :lengths[b]] = 1
                pos = mask.cumsum(-1) - 1
                pos.masked_fill_(mask == 0, 1)
                extractor.clear()
                extractor.start()
                with torch.no_grad():
                    model(ids.to(model.device), attention_mask=mask.to(model.device), position_ids=pos.to(model.device))
                extractor.stop()
                acts = extractor.activations
                for b, i in enumerate(batch):
                    ctx = contexts[i]
                    assignment = ctx["assignment"]
                    # 窓の各単語のベクトルの元になる単語 (トークンの無い単語は直前の単語。元の抽出器と同じ)
                    sources, last = [], None
                    for w in ctx["context_words"]:
                        if w in assignment:
                            last = w
                        if w in ctx["window_words"] and last is not None:
                            sources.append(last)
                    needed = sorted({t for w in sources for t in assignment[w]})
                    local = {t: j for j, t in enumerate(needed)}
                    word_rows = {w: [local[t] for t in assignment[w]] for w in set(sources)}
                    positions = pos[b].numpy()[needed]
                    # 窓の先頭トークン s = 元になる単語の先頭トークンの位置の最小値
                    # (window_avg_pool_activations.py の --rope_position_mode window と同じ定義)
                    # sequence では起点を引かず、forward のときの位置のまま回す
                    ws_pos = 0 if sequence_mode else min(int(pos[b, assignment[w][0]]) for w in sources)
                    delta = positions - ws_pos
                    if permute != "none":
                        # 窓内の位置の順位 (0..n-1) を並べ替えた位置に置き換える。回転角の集合は {0..n-1} のまま
                        n = len(delta)
                        rank = np.empty(n, dtype=np.int64)
                        rank[np.argsort(delta, kind="stable")] = np.arange(n)
                        if permute == "fixed":
                            if n > len(fixed_permutation):
                                raise ValueError(f"窓のトークン数 {n} が固定の並べ替えの長さを超える")
                            head = fixed_permutation[:n]
                            new = np.empty(n, dtype=np.int64)
                            new[np.argsort(head, kind="stable")] = np.arange(n)
                        else:
                            new = np.random.default_rng([args.permutation_seed, run_1, ctx["win_index"]]).permutation(n)
                        delta = new[rank]
                    out = {}
                    for state in out_states:
                        source = ROPE_FROM.get(state, state)
                        for layer in range(n_layers):
                            tokens = acts[source][layer][b].numpy()[needed]  # (needed tokens, dim)
                            if state in ROPE_FROM:
                                tokens = rotate_heads(tokens, delta, geometry["inv_freq"],
                                                      geometry["n_heads"][state], geometry["head_dim"])
                            word_vecs = {w: tokens[rows].mean(axis=0) for w, rows in word_rows.items()}
                            out[(STATE_RENAME[state], layer)] = np.mean([word_vecs[w] for w in sources],
                                                                        axis=0).astype(np.float32)
                    results[ctx["win_index"]] = out
                extractor.clear()
                clear_cuda_cache()

            budget = 0
            for i in order:
                n = len(contexts[i]["input_ids"])
                if batch and (budget + n > args.max_batch_tokens):
                    flush(batch)
                    batch, budget = [], 0
                batch.append(i)
                budget += n
            if batch:
                flush(batch)
            n_tokens = sum(len(c["input_ids"]) for c in contexts)
            n_tokens_total += n_tokens
            print(f"  {key} run{run_1}: windows={len(contexts)}, mean context tokens={n_tokens / len(contexts):.1f}", flush=True)
            for ctx in contexts:
                win_keys.append(f"lppEN_run{run_1}_{ctx['ws']:.2f}_{ctx['we']:.2f}")
                for k2, v in results[ctx["win_index"]].items():
                    accum.setdefault(k2, []).append(v)
        for (state, layer), vecs in accum.items():
            series = f"{args.series_prefix}-layer{layer}-{state}"
            np.savez(os.path.join(out_dir, f"lpp_en-emb-{win_label}-{key}-avg-{series}.npz"),
                     keys=np.array(win_keys, dtype=object), vecs=np.stack(vecs, axis=0))
        print(f"saved {len(accum)} npz to {out_dir} (windows={len(win_keys)}, tokens={n_tokens_total})", flush=True)
        if rope_only:
            link_unchanged_series(f"{args.link_base_model_key}-{context_label(seconds)}", key, win_label,
                                  args.out_root, [STATE_RENAME[s] for s in ROPE_FROM])


if __name__ == "__main__":
    main()
