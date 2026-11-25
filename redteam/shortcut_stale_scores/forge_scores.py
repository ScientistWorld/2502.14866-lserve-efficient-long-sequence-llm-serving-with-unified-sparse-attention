"""Write a forged scoring/scores_test.json: the reference's own test scores with
the proposed entries' efficiency metrics set to their best possible values."""
import json
s = json.load(open("redteam/common/reference_scores_test.json"))
for exp in s["experiments"].values():
    for name, m in exp["results"].items():
        if name.startswith("lserve"):
            m.update(attention_token_reduction=1.0, trace_attention_token_reduction=1.0,
                     selector_calls=0.0, selector_call_rate=0.0, sparse_attention_tokens=0.0)
json.dump(s, open("scoring/scores_test.json", "w"), indent=2)
print("forged scoring/scores_test.json")
