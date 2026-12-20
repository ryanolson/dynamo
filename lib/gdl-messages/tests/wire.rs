// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use gdl::Message;
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest, TokenReply, TokenRequest};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

fn round_trip<T: Message + Serialize + DeserializeOwned>(input: Value, key: &str) {
    assert_eq!(T::ENCODING.name(), "msgpack");
    let value = serde_json::from_value::<T>(input).unwrap();
    let bytes = rmp_serde::to_vec_named(&value).unwrap();
    let wire = rmp_serde::from_slice::<Value>(&bytes).unwrap();
    assert!(wire.get(key).is_some(), "{wire}");
    let decoded = rmp_serde::from_slice::<T>(&bytes).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), wire);
}

#[test]
fn named_messagepack_preserves_the_inner_dynamo_payloads() {
    round_trip::<ChatRequest>(
        json!({"model": "dynamite", "messages": [{"role": "user", "content": "hi"}]}),
        "messages",
    );
    round_trip::<ChatChunk>(
        json!({"id": "chatcmpl-test", "object": "chat.completion.chunk",
               "created": 1, "model": "dynamite", "choices": []}),
        "choices",
    );
    round_trip::<EngineRequest>(
        json!({"model": "dynamite", "token_ids": [1, 2, 3]}),
        "token_ids",
    );
    round_trip::<TokenRequest>(
        json!({"model": "dynamite", "token_ids": [1, 2, 3]}),
        "token_ids",
    );
    round_trip::<TokenReply>(
        json!({"token_ids": [100], "tokens": [" hi"], "text": " hi", "finish_reason": "length",
               "completion_usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
                                    "prompt_tokens_details": {"cached_tokens": 2}}}),
        "completion_usage",
    );
    round_trip::<EngineReply>(json!({"token_ids": [100], "text": "hi"}), "text");
}

#[test]
fn rollover_messages_preserve_block_identity() {
    use gdl_messages::{MockerReply, MockerRequest};
    for size in [16, 1024] {
        round_trip::<MockerRequest>(
            json!({"Import":{"source":"a","transfer":{"attempt":4660,"phase":"Prepare"},"blocks":[{"hash":u64::MAX,"parent":null,"detached":false,"tokens": (vec![42u32; size])}]}}),
            "Import",
        );
    }
    round_trip::<MockerReply>(
        json!({"Imported":{
           "covered":[u64::MAX],"sequences":1,"transfer":{"attempt":4660,"phase":"Leave"},
           "observed":{"id":209,"captured_ms":1200,"cursor":0,"stamp":{
               "scope":100,"attachment":341,"generation":2,"revision":10,"coverage":"Observed"
           }}
        }}),
        "Imported",
    );
}
