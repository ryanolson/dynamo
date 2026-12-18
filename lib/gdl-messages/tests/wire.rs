// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use gdl::Message;
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest};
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
    round_trip::<EngineReply>(json!({"token_ids": [100], "text": "hi"}), "text");
}
