"""Send made-up payments to the API, so the dashboard has something to show.

    python scripts/demo_traffic.py --seconds 120

The payments are random, not PaySim, so the share sent for review means nothing here.
"""

import argparse
import json
import random
import time
import urllib.error
import urllib.request

TYPES = {"CASH_OUT": 35, "PAYMENT": 34, "CASH_IN": 22, "TRANSFER": 8, "DEBIT": 1}


def make_payment(rng: random.Random) -> dict:
    kind = rng.choices(list(TYPES), weights=list(TYPES.values()))[0]
    payment = {"type": kind, "amount": round(rng.lognormvariate(11, 1.5), 2)}
    payment["hour"] = rng.randrange(8, 22) if rng.random() < 0.97 else rng.randrange(0, 6)
    if rng.random() < 0.01:
        payment["amount"] = -1  # a bad request now and then
    return payment


def send(url: str, payment: dict) -> int:
    request = urllib.request.Request(
        f"{url}/predict", json.dumps(payment).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--per-second", type=float, default=20)
    args = parser.parse_args()

    rng = random.Random()
    sent: dict[int, int] = {}
    end = time.monotonic() + args.seconds
    print(f"Sending about {args.per_second:g} payments a second. Press Ctrl+C to stop.")
    try:
        while time.monotonic() < end:
            status = send(args.url, make_payment(rng))
            sent[status] = sent.get(status, 0) + 1
            time.sleep(1 / args.per_second)
    except KeyboardInterrupt:
        pass
    except urllib.error.URLError as error:
        raise SystemExit(f"Cannot reach {args.url}: {error.reason}. Is the API running?") from None
    print("Answers by status code:", sent)


if __name__ == "__main__":
    main()
