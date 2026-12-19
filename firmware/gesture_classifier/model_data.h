// PLACEHOLDER. Overwritten by python/export_c_array.py.
//
// Train and quantize a model, then run:
//   python python/export_c_array.py
// The sketch detects this placeholder and stops with a clear message.
#pragma once

#include <stdint.h>

#define MODEL_DATA_PLACEHOLDER 1

alignas(16) const unsigned char g_model[] = {0x00};
const unsigned int g_model_len = 1;
