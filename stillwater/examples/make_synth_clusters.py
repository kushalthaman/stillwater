import argparse
import json
import random
from datetime import datetime

BASE_WORDS = [
  "the","quick","brown","fox","jumps","over","the","lazy","dog",
  "lorem","ipsum","dolor","sit","amet","consectetur","adipiscing","elit",
  "data","curation","pipeline","distributed","arrow","duckdb","token",
]


def perturb(words, p_edit=0.1):
  out = []
  for w in words:
    if random.random() < p_edit:
      # small edit: drop/duplicate/swap case
      r = random.random()
      if r < 0.33:
        continue
      elif r < 0.66:
        out.append(w)
        out.append(w)
      else:
        out.append(w.upper())
    else:
      out.append(w)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--clusters", type=int, default=1000)
  ap.add_argument("--members", type=int, default=10)
  ap.add_argument("--near_dup_frac", type=float, default=0.5)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  random.seed(args.seed)
  with open(args.out, "w") as f:
    for c in range(args.clusters):
      base_len = random.randint(80, 400)
      base_text = [random.choice(BASE_WORDS) for _ in range(base_len)]
      for m in range(args.members):
        near = (random.random() < args.near_dup_frac)
        words = perturb(base_text, 0.1) if near else base_text
        text = " ".join(words)
        url = f"https://example{c%50}.com/cluster/{c}/doc/{m}"
        rec = {
          "url": url,
          "text": text,
          "date": datetime.utcnow().strftime("%Y-%m-%d"),
          "status": 200,
          "mime": "text/plain",
          "source": "synth_cluster",
          "cluster_id": f"cluster-{c}",
        }
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
  main()
