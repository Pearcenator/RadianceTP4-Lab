/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn */
/* ktq_eblock_quant.h -- the `ktq_eblock` quantiser: BF16 lookup tables in lossless checked blocks. */
#ifndef LQ_EBLOCK_H
#define LQ_EBLOCK_H

#include "rad_quant.h"

namespace lq {
const RadQuantizerInfo& eblock_info();
}

#endif /* LQ_EBLOCK_H */
