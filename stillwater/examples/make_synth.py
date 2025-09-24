#ignore: synthetic test file

import argparse
import json
import random
from datetime import datetime

WORDS = [
  "the","quick","brown","fox","jumps","over","the","lazy","dog",
  "lorem","ipsum","dolor","sit","amet","consectetur","adipiscing","elit",
]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--n", type=int, default=200)
  args = ap.parse_args()

  random.seed(0)
  with open(args.out, "w") as f:
    for i in range(args.n):
      url = f"https://example{i%7}.com/page/{i}"
      nwords = random.randint(30, 400)
      text = " ".join(random.choice(WORDS) for _ in range(nwords))
      rec = {
        "url": url,
        "text": text,
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
        "status": 200,
        "mime": "text/plain",
        "source": "synth"
      }
      f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
  main()
