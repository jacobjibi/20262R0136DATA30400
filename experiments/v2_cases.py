"""Generate six review-matching case studies locally from held-out ranks and catalog cues."""

import argparse
from collections import Counter
import csv
import random
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import torch

from src.config import RESULTS_DIR
from src.cascade import NESTED, take, top_columns
from src.data import (
    clean_text,
    get_instances,
    gold_indices,
    load_catalog,
    product_text,
    review_texts,
)
from src.evaluate import ranks_of_gold
from src.fusion import rank_by
from src.large_inputs import RUNS, TAGS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def terms(text):
    return {
        t
        for t in re.findall("[a-z0-9]+", text.lower())
        if t not in ENGLISH_STOP_WORDS and (len(t) > 2 or t.isdigit())
    }


def cases(tag, encoder):
    records = get_instances("val")
    catalog = load_catalog()
    gold = gold_indices(records)
    qid = [r["query_id"] for r in records]
    with np.load(RUNS / "stage1_v2_ranks_val.npz") as f:
        assert np.array_equal(f["qid"], qid)
        ranks = dict(zip(f["columns"], f["ranks"].T))
    with (
        np.load(RUNS / f"{TAGS[encoder]}_val.npz") as ce,
        np.load(RUNS / f"{tag}_final_val.npz") as final,
        np.load(RUNS / f"{tag}_val.npz") as model,
    ):
        assert np.array_equal(ce["idx"], final["idx"]) and np.array_equal(ce["qid"], qid)
        assert np.array_equal(final["qid"], qid)
        assert np.array_equal(model["qid"], qid) and np.array_equal(model["idx"], final["idx"])
        cross = ranks_of_gold(rank_by(ce["idx"], ce["ce"]), gold)
        ranked = rank_by(final["idx"], final["scores"])
        last = ranks_of_gold(ranked, gold)
        before = ranks_of_gold(rank_by(model["idx"], model["joint"]), gold)
        eligible = np.ones(len(gold), dtype=bool)
        if "e5_depth" in model:
            with np.load(NESTED) as inner:
                assert np.array_equal(inner["idx"][:, 0], model["idx"])
                assert np.array_equal(inner["fold"], model["fold"])
                prior = inner["joint"][model["fold"], np.arange(len(gold)), 0]
            head = top_columns(prior, int(model["e5_depth"]))
            assert model["encoder"] == encoder == "E5-warm"
            eligible = (take(model["idx"], head) == gold[:, None]).any(1)
        packed = "packed_idx" in model
        if packed:
            short = model["packed_idx"]
            first = ranks_of_gold(short, gold)
            e7 = ranks_of_gold(rank_by(short, model["packed"]), gold)
            assert np.array_equal(first > 0, e7 > 0)
            eligible &= first > 0
    assert np.array_equal(last > 0, cross > 0)
    bm, bi = ranks["meta"], ranks["C8"]
    hit = (last > 0) & (last <= 10)
    miss = last > 10
    df = Counter(term for doc in catalog for term in terms(product_text(doc)))
    groups = [
        (
            "dense recovery",
            hit & (bm > 10) & (bi <= 10),
            "The bi-encoder retrieved this item even though the lexical baseline missed the cut. The final model retained it.",
        ),
        (
            "lexical recovery",
            hit & (bm <= 10) & (bi > 10),
            "Exact wording helped BM25 retrieve the correct item. Combining signals recovered a product that the standalone bi-encoder missed.",
        ),
        (
            "reranking recovery",
            hit & (bm > 10) & (bi > 10) & (cross <= 10),
            "Both independent retrieval signals missed the top ten. The cross-encoder placed the gold in range when it could compare query and product jointly.",
        ),
        (
            "near miss",
            miss & (last <= 15),
            "The correct product reached the candidate pool and narrowly missed the cutoff. Small differences in the competing products matter here.",
        ),
        (
            "lost lexical hit",
            miss & (bm <= 10),
            "The lexical baseline already had a hit. The final ranking gave too much weight to alternative evidence for this query.",
        ),
        (
            "within-pool confusion",
            miss & (bm > 10) & (bi > 10) & (cross > 10),
            "All three individual methods missed the cutoff despite candidate coverage. A wider pool alone cannot fix this ordering error.",
        ),
    ]
    outputs = []
    used = set()
    for label, valid, interpretation in groups:
        options = []
        for i in np.flatnonzero(valid & eligible):
            if i in used:
                continue
            d = catalog[gold[i]]
            alt = catalog[ranked[i, 1 if last[i] == 1 else 0]]
            g, a = terms(product_text(d)), terms(product_text(alt))
            reviews = Counter(t for text in review_texts(records[i]) for t in terms(text))

            def cues(tokens):
                common = tokens & reviews.keys()
                return sorted(common, key=lambda t: (-reviews[t], df[t], t))[:4]

            specific, shared, rival = cues(g - a), cues(g & a), cues(a - g)
            if not specific or not (shared or rival):
                continue
            support = [
                sum(bool(terms(text) & words) for text in review_texts(records[i]))
                for words in (g - a, a - g)
            ]

            def show(words):
                return ", ".join(f"{w} ({reviews[w]}/5)" for w in words) or "none"

            title = terms(clean_text(d.get("title")))
            other = terms(clean_text(alt.get("title")))
            similarity = len(title & other) / max(1, len(title | other))
            score = (len(specific) + len(shared) + len(rival), similarity, -last[i])
            row = dict(
                outcome="success" if hit[i] else "failure",
                case=label,
                query_id=qid[i],
                gold_item_id=d["item_id"],
                rival_item_id=alt["item_id"],
                bm25_rank=bm[i],
                c8_rank=bi[i],
                cross_encoder=encoder,
                cross_rank=cross[i],
                pre_match_rank=before[i],
                **(dict(first_match_rank=first[i], e7_rank=e7[i]) if packed else {}),
                final_rank=last[i],
                gold_title=clean_text(d.get("title")),
                rival_title=clean_text(alt.get("title")),
                gold_cues=show(specific),
                shared_cues=show(shared),
                rival_cues=show(rival),
                title_jaccard=f"{similarity:.3f}",
                gold_only_support=support[0],
                rival_only_support=support[1],
                analysis=interpretation,
            )
            options.append((score, i, row))
        if not options:
            raise ValueError(f"No verified example for {label}")
        _, i, row = max(options, key=lambda item: item[0])
        used.add(i)
        outputs.append(row)
    assert len(used) == 6 and sum(r["outcome"] == "success" for r in outputs) == 3
    with (RESULTS_DIR / f"{tag}_cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=outputs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    lines = [
        "# Six held-out product matches",
        "",
        "These are deliberately chosen examples from the 2,000-query validation split. All six gold items reached the top-100 pool and passed every pair-scoring gate. BM25 and C8 ranks use the full catalog. The cross-encoder rank uses its complete 100-candidate development scores. The fitted ranker uses only the eligible scores. The rival is the highest-ranked incorrect item. Each cue is a catalog token followed by the number of the five reviews containing it. These overlaps suggest explanations but do not establish which tokens caused a score.",
        "",
    ]
    for row in outputs:
        lines.extend(
            [
                f"## {row['outcome'].title()} · {row['case']}",
                "",
                f"The gold for query `{row['query_id']}` was **{row['gold_item_id']}** ({row['gold_title']}). Its strongest rival was **{row['rival_item_id']}** ({row['rival_title']}).",
                "",
                f"BM25 ranked the gold {row['bm25_rank']}, C8 ranked it {row['c8_rank']} and {encoder} ranked it {row['cross_rank']}. The joint ranker placed it at {row['pre_match_rank']} before global matching. "
                + (
                    f"The first matching pass put it at {row['first_match_rank']}. E7 alone placed it at {row['e7_rank']} among those 16. "
                    if packed
                    else ""
                )
                + f"It finished at **{row['final_rank']}**.",
                "",
                f"- Gold-only cues — {row['gold_cues']}",
                f"- Shared cues — {row['shared_cues']}",
                f"- Rival-only cues — {row['rival_cues']}",
                "",
                row["analysis"]
                + f" Across all catalog terms, {row['gold_only_support']} of five reviews contain a term unique to the gold in this pair and {row['rival_only_support']} contain one unique to the rival. The title token sets have Jaccard similarity {row['title_jaccard']}.",
                "",
            ]
        )
    (RESULTS_DIR / f"{tag}_cases.md").write_text("\n".join(lines))
    print("verified cases", len(outputs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("encoder", choices=["BERT", "E5-warm"])
    args = parser.parse_args()
    cases(args.tag, args.encoder)
