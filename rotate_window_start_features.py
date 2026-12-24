"""窓の先頭から数えた位置で回した Q/K with RoPE の窓平均 (Window start、extract_llm_context_window_activations.py の
既定) に、窓ごとの追加回転 R(s) を掛けた特徴を作る (親リポジトリの research icml_lpp_rope_position_controls.md の
「開始位置の揺れ」の実験)。

窓の単語のトークンの位置を、窓の先頭を 0 として j と書くと、Window start の窓平均は mean_j R(j) q_j である。窓の全トークンに
同じ追加の位置 s を足すと R(s + j) = R(s) R(j) なので、その窓平均は R(s) mean_j R(j) q_j になり、保存済みの窓平均に R(s) を
掛けるだけで作れる (forward はし直さない)。s を窓ごとにどう決めるかで、次のモデルキーを作る
(<base> は --base_model_key、例 llama-3.2-1b-ctx10s)。

- ``<base>-sfix<S>``: 全窓で同じ s = S (既定 36)。理屈の上では Window start と同じ情報で、X の次元ごとの標準化が回転に
  不変でない分だけ違い得る (その対照)
- ``<base>-srand<A>``: s = S + U{-A, ..., A} (窓ごとに独立な一様乱数、seed 固定)。揺れの幅を A で変える
- ``<base>-sreal``: 実際の文脈の先頭からの s (窓の先頭トークンの forward のときの位置。Context start と同じになるはず)
- ``<base>-sshuf``: 実際の s を run の中で窓のあいだでシャッフルしたもの (分布は保ち、刺激や時刻との対応を崩す)

実際の s は extract_llm_context_window_activations.py と同じ規則で、--context_seconds の文脈を tokenizer で数え直して決める
(BOS = 0、窓の先頭トークン = 窓の単語の先頭トークンの最小の位置)。

Q/K with RoPE の npz だけを書き、他の state は <base> の npz への相対 symlink で埋める。

使い方 (cwd=external/MindTransformer、CPU で足りる):
  python rotate_window_start_features.py --config config_lpp_llama.yaml --model meta-llama/Llama-3.2-1B-Instruct \\
      --base_model_key llama-3.2-1b-ctx10s --context_seconds 10 \\
      --variants sfix36 srand4 srand22 srand100 srand500 sreal sshuf \\
      --out_root /gpudata/ssd1/h-sato/fmri2music-alt/data/speech/speech-emb
"""
import argparse
import os
import re

import joblib
import numpy as np
from transformers import AutoTokenizer

from config_utils import load_config
from extract_llm_context_window_activations import assign_tokens, build_contexts, load_run_text, word_char_spans
from window_avg_pool_activations import (
    ACT_DIR, link_unchanged_series, load_rope_geometry, make_windows, rotate_heads,
)

WIN_LABEL = "window10s-stride2s"
ROPE_STATES = {"per_head_q_rope": "q-with-rope", "per_head_k_rope": "k-with-rope"}


def window_start_positions(config, model, seconds, prefix_token=None):
    """{窓 ID: s}。s は文脈を forward したときの窓の先頭トークンの位置 (系列の先頭 = 0)。"""
    tokenizer = AutoTokenizer.from_pretrained(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    n_prefix = 0
    if prefix_token is not None:
        n_prefix = 1
    oo = joblib.load(os.path.join(ACT_DIR, "onsets_offsets_lpp_en.gz"))
    max_tokens = config["text_processing"]["processing"]["max_tokens"]
    out = {}
    for run_1 in range(1, len(oo) + 1):
        onsets = np.asarray(oo[run_1 - 1][0], dtype=float)
        duration = float(np.asarray(oo[run_1 - 1][1]).max())
        text = load_run_text(config, run_1)
        spans = word_char_spans(tokenizer, text, model, run_1, max_tokens)
        for ctx in build_contexts(text, spans, onsets, make_windows(duration, 10.0, 2.0), seconds):
            enc = tokenizer(ctx["text"], return_offsets_mapping=True)
            assignment = assign_tokens(list(enc["offset_mapping"]), ctx["word_starts"])
            sources, last = [], None
            for w in ctx["context_words"]:
                if w in assignment:
                    last = w
                if w in ctx["window_words"] and last is not None:
                    sources.append(last)
            s = n_prefix + min(assignment[w][0] for w in sources)
            out[f"lppEN_run{run_1}_{ctx['ws']:.2f}_{ctx['we']:.2f}"] = s
    return out


def variant_offsets(name, keys, real, fixed, seed):
    """窓ごとの s (keys の順)。"""
    runs = np.array([int(re.match(r"lppEN_run(\d+)_", k).group(1)) for k in keys])
    if name.startswith("sfix"):
        return np.full(len(keys), int(name[4:]), dtype=np.int64)
    if name.startswith("srand"):
        width = int(name[5:])
        rng = np.random.default_rng(seed)
        return fixed + rng.integers(-width, width + 1, size=len(keys))
    s = np.array([real[k] for k in keys], dtype=np.int64)
    if name == "sreal":
        return s
    if name == "sshuf":
        rng = np.random.default_rng(seed)
        out = s.copy()
        for r in np.unique(runs):
            idx = np.flatnonzero(runs == r)
            out[idx] = s[rng.permutation(idx)]
        return out
    raise ValueError(f"未知の variant: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_model_key", required=True, help="Window start の特徴のモデルキー (例 llama-3.2-1b-ctx10s)")
    parser.add_argument("--context_seconds", type=float, required=True, help="base の文脈の秒数 (実際の s を数えるのに使う)")
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--fixed_offset", type=int, default=36, help="srand の中心")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prefix_token", default=None, help="Qwen3 は <|im_start|> (s を 1 ずらす)")
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    geometry = load_rope_geometry(args.model)
    real = window_start_positions(config, args.model, args.context_seconds, args.prefix_token)
    base_dir = os.path.join(args.out_root, args.base_model_key)
    prefix = f"lpp_en-emb-{WIN_LABEL}-{args.base_model_key}-avg-"
    files = sorted(f for f in os.listdir(base_dir) if f.startswith(prefix)
                   and any(f.endswith(f"-{s}.npz") for s in ROPE_STATES.values()))
    print(f"base rope npz: {len(files)}, windows with s: {len(real)}", flush=True)
    for name in args.variants:
        key = f"{args.base_model_key}-{name}"
        out_dir = os.path.join(args.out_root, key)
        os.makedirs(out_dir, exist_ok=True)
        offsets = None
        for f in files:
            series = f[len(prefix):-len(".npz")]
            state = next(k for k, v in ROPE_STATES.items() if series.endswith(f"-{v}"))
            d = np.load(os.path.join(base_dir, f), allow_pickle=True)
            keys = [str(k) for k in d["keys"]]
            if offsets is None:
                offsets = variant_offsets(name, keys, real, args.fixed_offset, args.seed)
            vecs = rotate_heads(d["vecs"], offsets, geometry["inv_freq"], geometry["n_heads"][state],
                                geometry["head_dim"]).astype(np.float32)
            np.savez(os.path.join(out_dir, f"lpp_en-emb-{WIN_LABEL}-{key}-avg-{series}.npz"),
                     keys=np.array(keys, dtype=object), vecs=vecs)
        print(f"{key}: wrote {len(files)} npz (s mean {offsets.mean():.1f}, sd {offsets.std():.1f})", flush=True)
        link_unchanged_series(args.base_model_key, key, WIN_LABEL, args.out_root, list(ROPE_STATES.values()))


if __name__ == "__main__":
    main()
