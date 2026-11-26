from __future__ import annotations

import argparse

from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine


SYSTEM = (
    "你是电商平台客服。回答要准确、简洁、礼貌；不得虚构订单、物流、库存或退款结果；"
    "涉及账户操作时说明所需信息，超出权限时转人工。"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--query", default="快递显示签收了，但是我没有收到，怎么办？")
    args = parser.parse_args()

    engine = TransformersEngine(
        args.model,
        adapters=[args.adapter],
        max_batch_size=1,
        torch_dtype="bfloat16",
        attn_impl="sdpa",
        device_map="auto",
        use_hf=False,
    )
    request = InferRequest(
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": args.query},
        ],
        chat_template_kwargs={"enable_thinking": False},
    )
    config = RequestConfig(max_tokens=160, temperature=0)
    response = engine.infer([request], request_config=config)[0]
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
