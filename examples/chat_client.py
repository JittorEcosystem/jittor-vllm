#!/usr/bin/env python3
"""Chat with an existing OpenAI-compatible server using the official SDK."""
import argparse
import os


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    from openai import OpenAI
    # Local unauthenticated servers still require a nonempty SDK API-key value.
    key = os.environ.get("OPENAI_API_KEY") or "local-jittor-placeholder"
    with OpenAI(base_url=args.base_url, api_key=key, timeout=60, max_retries=0) as client:
        response = client.chat.completions.create(
            model=args.model, messages=[{"role": "user", "content": args.message}],
            max_tokens=args.max_tokens, temperature=0, stream=args.stream,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        if args.stream:
            for chunk in response:
                for choice in chunk.choices:
                    content = choice.delta.content
                    if content:
                        print(content, end="", flush=True)
            print()
        else:
            if not response.choices or response.choices[0].message.content is None:
                raise RuntimeError("Server returned no assistant message")
            print(response.choices[0].message.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
