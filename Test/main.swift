//
//  main.swift
//  MLXAne
//
//  Created by Nikita Rodin on 10.02.25.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXRandom
import MLXFast

let key = MLXRandom.key(0)
let value = MLXRandom.uniform(-100.0 ..< 100, [2,4,6], key: key, stream: .cpu)
let f16 = value.asType(.float16)
let f32 = value.asType(.float32)
print(f32)
print(f16.allClose(f16.convertToTensor().mlxArray).item(Bool.self))
print(f32.allClose(f32.convertToTensor().mlxArray).item(Bool.self))

let dims = 4
let trad = false
let base: Float = 1.0
let scale: Float = 1.0
let offset = 0
let orig = MLXFast.RoPE(f32, dimensions: dims, traditional: trad, base: base, scale: scale, offset: offset, stream: .cpu)
let pepega = MLXFast.rope(input: f32.convertToTensor(), dims: dims, traditional: trad, base: base, scale: scale, offset: offset)

print(orig.allClose(pepega.mlxArray).item(Bool.self))
print(orig - pepega.mlxArray)
