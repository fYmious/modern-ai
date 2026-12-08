import statistics
import time

import requests

API_URL = "http://127.0.0.1:8000/predict"
INPUTS = [-5.0, -2.0, 0.0, 2.0, 5.0]
REPEATS = 4
TIMEOUT = 5


def main():
    client_latencies = []
    server_latencies = []

    total_requests = len(INPUTS) * REPEATS
    print(f"Sending {total_requests} requests to {API_URL}\n")

    for repeat in range(REPEATS):
        for x in INPUTS:
            start = time.perf_counter()

            response = requests.post(
                API_URL,
                json={"x": x},
                timeout=TIMEOUT,
            )

            client_latency = (time.perf_counter() - start) * 1000
            response.raise_for_status()

            data = response.json()

            client_latencies.append(client_latency)
            server_latencies.append(data["latency_ms"])

            print(
                f"x={x:>5.1f} | "
                f"prediction={data['prediction']:>10.6f} | "
                f"server={data['latency_ms']:>8.4f} ms | "
                f"client={client_latency:>8.3f} ms"
            )

    print(f"requests: {len(client_latencies)}")
    print(
        f"average client latency: "
        f"{statistics.mean(client_latencies):.3f} ms"
    )
    print(f"min client latency: {min(client_latencies):.3f} ms")
    print(f"max client latency: {max(client_latencies):.3f} ms")
    print(
        f"average server inference: "
        f"{statistics.mean(server_latencies):.4f} ms"
    )


if __name__ == "__main__":
    main()
