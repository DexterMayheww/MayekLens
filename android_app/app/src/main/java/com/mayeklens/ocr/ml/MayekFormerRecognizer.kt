package com.mayeklens.ocr.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * On-device INT8 MayekFormer-2D v2.1 recognizer via ONNX Runtime (`arm64-v8a` NEON).
 *
 * Phase 2.1 parity-verified preprocessing (`scripts/verify_mobile_pipeline.py`):
 * - Aspect-preserving resize to `H=64` with dynamic mult-of-32 width alignment (`<= 768`)
 * - Safe dark-mode auto-polarity inversion (strictly uniform grayscale dark-mode UI; never
 *   touches colorful MV subtitles or warm/noisy scenes)
 * - Median-edge right-padding matching `src/mayek_ocr/data/dataset.py:89` (eliminates harsh
 *   white-edge cliffs & trailing digit hallucinations)
 */
class MayekFormerRecognizer(
    private val env: OrtEnvironment,
    val vocab: MeeteiVocab,
    private val ctcSession: OrtSession,
    private val refineSession: OrtSession?,
) {
    val supportsUltraRefine: Boolean get() = refineSession != null

    data class LinePrediction(
        val text: String,
        val confidence: Float,
    )

    private fun selectDynamicWidth(scaledW: Int): Int {
        val maxW = vocab.widthBuckets.lastOrNull() ?: 768
        // +16px right margin for CTC trailing blank stability, snapped to multiple of 32
        val aligned = ((scaledW + 16 + 31) / 32) * 32
        return min(maxW, max(96, aligned))
    }

    /**
     * Detect uniform grayscale dark-mode UI screenshots (light text on `#000000`–`#282828` background)
     * while strictly leaving colorful MV subtitles and camera scenes untouched.
     */
    private fun shouldInvertDarkMode(pixels: IntArray, w: Int, h: Int): Boolean {
        if (h < 12 || w < 12) return false

        val borderCap = (2 * w * 2) + max(0, (h - 4) * 4)
        val bLums = FloatArray(borderCap)
        val bChromas = FloatArray(borderCap)
        var bCount = 0

        fun addBorderPixel(px: Int) {
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            bLums[bCount] = 0.299f * r + 0.587f * g + 0.114f * b
            bChromas[bCount] = (max(r, max(g, b)) - min(r, min(g, b))).toFloat()
            bCount++
        }

        for (y in 0 until 2) {
            val row = y * w
            for (x in 0 until w) addBorderPixel(pixels[row + x])
        }
        for (y in (h - 2) until h) {
            val row = y * w
            for (x in 0 until w) addBorderPixel(pixels[row + x])
        }
        for (y in 2 until (h - 2)) {
            val row = y * w
            addBorderPixel(pixels[row])
            addBorderPixel(pixels[row + 1])
            addBorderPixel(pixels[row + w - 2])
            addBorderPixel(pixels[row + w - 1])
        }
        if (bCount == 0) return false

        bLums.sort(0, bCount)
        bChromas.sort(0, bCount)
        val borderLum = bLums[bCount / 2]
        val borderSpread = bLums[((bCount - 1) * 85) / 100] - bLums[((bCount - 1) * 15) / 100]
        val borderChroma = bChromas[bCount / 2]

        if (borderLum >= 75f || borderChroma >= 24f || borderSpread >= 35f) return false

        val iy0 = min(6, h / 4)
        val iy1 = max(h - 6, (3 * h) / 4)
        val ix0 = min(4, w / 4)
        val ix1 = max(w - 4, (3 * w) / 4)
        val iTotal = (iy1 - iy0) * (ix1 - ix0)
        if (iTotal <= 0) return false

        val iLums = FloatArray(iTotal)
        var iCount = 0
        for (y in iy0 until iy1) {
            val row = y * w
            for (x in ix0 until ix1) {
                val px = pixels[row + x]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                iLums[iCount++] = 0.299f * r + 0.587f * g + 0.114f * b
            }
        }
        iLums.sort(0, iCount)
        val p92 = iLums[((iCount - 1) * 92) / 100]
        if (p92 <= borderLum + 70f) return false

        val brightThresh = borderLum + 60f
        val fgChromas = FloatArray(iTotal)
        var fgCount = 0
        for (y in iy0 until iy1) {
            val row = y * w
            for (x in ix0 until ix1) {
                val px = pixels[row + x]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                if (lum >= brightThresh) {
                    fgChromas[fgCount++] = (max(r, max(g, b)) - min(r, min(g, b))).toFloat()
                }
            }
        }
        if (fgCount < 8) return false
        fgChromas.sort(0, fgCount)
        return fgChromas[fgCount / 2] < 30f
    }

    /**
     * Aspect-preserving resize to H=64, optional dark-mode polarity normalization,
     * median-edge right-padding to dynamic width (multiple of 32), normalized to [-1, 1].
     */
    private fun preprocessLine(crop: Bitmap): Pair<FloatArray, Int> {
        val targetH = vocab.imgHeight
        val maxW = vocab.widthBuckets.lastOrNull() ?: 768
        val scale = targetH.toFloat() / max(crop.height, 1)
        val scaledW = min(maxW, max(16, (crop.width * scale).roundToInt()))
        val bucketW = selectDynamicWidth(scaledW)

        val resized = if (crop.width == scaledW && crop.height == targetH) {
            crop
        } else if (crop.height > targetH * 2 && crop.width > scaledW * 2) {
            // Progressive 2x mipmap halving before final resize preserves tiny 2-3px Unap (ꯨ) notches under Apun (꯭)
            var cur = crop
            while (cur.height > targetH * 2 && cur.width > scaledW * 2) {
                val next = Bitmap.createScaledBitmap(cur, max(scaledW, cur.width / 2), max(targetH, cur.height / 2), true)
                if (cur !== crop) cur.recycle()
                cur = next
            }
            val fin = Bitmap.createScaledBitmap(cur, scaledW, targetH, true)
            if (cur !== crop) cur.recycle()
            fin
        } else {
            Bitmap.createScaledBitmap(crop, scaledW, targetH, true)
        }
        val pixels = IntArray(scaledW * targetH)
        resized.getPixels(pixels, 0, scaledW, 0, 0, scaledW, targetH)
        if (resized !== crop) resized.recycle()

        val invert = shouldInvertDarkMode(pixels, scaledW, targetH)

        // Compute median RGB of the rightmost 4 columns (exact mirror of `dataset.py:89`)
        val edgeCols = min(4, scaledW)
        val edgeCount = targetH * edgeCols
        val edgeR = IntArray(edgeCount)
        val edgeG = IntArray(edgeCount)
        val edgeB = IntArray(edgeCount)
        var ei = 0
        for (y in 0 until targetH) {
            val row = y * scaledW
            for (x in (scaledW - edgeCols) until scaledW) {
                val px = pixels[row + x]
                var r = (px ushr 16) and 0xFF
                var g = (px ushr 8) and 0xFF
                var b = px and 0xFF
                if (invert) {
                    r = 255 - r; g = 255 - g; b = 255 - b
                }
                edgeR[ei] = r
                edgeG[ei] = g
                edgeB[ei] = b
                ei++
            }
        }
        edgeR.sort()
        edgeG.sort()
        edgeB.sort()
        val padR = edgeR[edgeCount / 2] / 127.5f - 1f
        val padG = edgeG[edgeCount / 2] / 127.5f - 1f
        val padB = edgeB[edgeCount / 2] / 127.5f - 1f

        val plane = bucketW * targetH
        val chw = FloatArray(3 * plane)
        for (y in 0 until targetH) {
            val srcRow = y * scaledW
            val dstRow = y * bucketW
            for (x in 0 until scaledW) {
                val px = pixels[srcRow + x]
                var r = (px ushr 16) and 0xFF
                var g = (px ushr 8) and 0xFF
                var b = px and 0xFF
                if (invert) {
                    r = 255 - r; g = 255 - g; b = 255 - b
                }
                val idx = dstRow + x
                chw[idx] = r / 127.5f - 1f
                chw[plane + idx] = g / 127.5f - 1f
                chw[2 * plane + idx] = b / 127.5f - 1f
            }
            for (x in scaledW until bucketW) {
                val idx = dstRow + x
                chw[idx] = padR
                chw[plane + idx] = padG
                chw[2 * plane + idx] = padB
            }
        }
        return chw to bucketW
    }

    fun recognizeLine(
        crop: Bitmap,
        useUltraRefine: Boolean = false,
        confThreshold: Float = 0.72f,
        maxPasses: Int = 1,
    ): LinePrediction {
        val (chw, bucketW) = preprocessLine(crop)
        val imgTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chw),
            longArrayOf(1L, 3L, vocab.imgHeight.toLong(), bucketW.toLong()),
        )

        imgTensor.use { t ->
            ctcSession.run(mapOf("images" to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val ctcBatch = res[0].value as Array<Array<FloatArray>>
                val decoded = vocab.decodeCtcLogits(ctcBatch[0])

                val refSess = refineSession
                if (!useUltraRefine || refSess == null || decoded.tokenIds.isEmpty()) {
                    return LinePrediction(decoded.text, decoded.meanConfidence)
                }

                // Check if any token falls below confThreshold before invoking OrthoRefine-2D
                val needsRefine = decoded.tokenConfs.any { it < confThreshold }
                if (!needsRefine) {
                    return LinePrediction(decoded.text, decoded.meanConfidence)
                }

                // Run iterative bidirectional OrthoRefine-2D over 2D encoder grid
                val gridTensor = res[1] as OnnxTensor
                val maxContent = min(decoded.tokenIds.size, 158)
                val seqLen = maxContent + 2
                val curIds = LongArray(seqLen)
                val curConfs = FloatArray(seqLen) { 1f }
                curIds[0] = vocab.bosId.toLong()
                for (i in 0 until maxContent) {
                    curIds[i + 1] = decoded.tokenIds[i].toLong()
                    curConfs[i + 1] = decoded.tokenConfs[i]
                }
                curIds[seqLen - 1] = vocab.eosId.toLong()

                for (pass in 0 until maxPasses) {
                    val lowMask = BooleanArray(seqLen)
                    var anyLow = false
                    for (i in 1 until seqLen - 1) {
                        if (curConfs[i] < confThreshold) {
                            lowMask[i] = true
                            anyLow = true
                        }
                    }
                    if (!anyLow) break

                    val maskedIds = curIds.copyOf()
                    for (i in 1 until seqLen - 1) {
                        if (lowMask[i]) maskedIds[i] = vocab.maskId.toLong()
                    }
                    val idsTensor = OnnxTensor.createTensor(
                        env,
                        LongBuffer.wrap(maskedIds),
                        longArrayOf(1L, seqLen.toLong()),
                    )
                    idsTensor.use { idT ->
                        refSess.run(mapOf("token_ids" to idT, "grid_2d" to gridTensor)).use { refRes ->
                            @Suppress("UNCHECKED_CAST")
                            val refLogits = (refRes[0].value as Array<Array<FloatArray>>)[0]
                            for (i in 1 until seqLen - 1) {
                                if (!lowMask[i]) continue
                                val step = refLogits[i]
                                var bestId = 0
                                var maxV = step[0]
                                for (k in 1 until step.size) {
                                    if (step[k] > maxV) {
                                        maxV = step[k]
                                        bestId = k
                                    }
                                }
                                var sumExp = 0.0
                                for (v in step) sumExp += exp((v - maxV).toDouble())
                                curIds[i] = bestId.toLong()
                                curConfs[i] = (1.0 / sumExp).toFloat()
                            }
                        }
                    }
                }

                val finalIds = ArrayList<Int>(maxContent)
                val finalConfs = ArrayList<Float>(maxContent)
                for (i in 1 until seqLen - 1) {
                    val tid = curIds[i].toInt()
                    if (tid == vocab.eosId) break
                    if (tid != vocab.padId && tid != vocab.bosId && tid != vocab.maskId && tid != vocab.blankId) {
                        finalIds.add(tid)
                        finalConfs.add(curConfs[i])
                    }
                }
                val finalText = vocab.repairOrthotactics(vocab.decodeTokenIds(finalIds.toIntArray()))
                val meanConf = if (finalConfs.isEmpty()) decoded.meanConfidence else finalConfs.sum() / finalConfs.size
                return LinePrediction(finalText, meanConf)
            }
        }
    }

    fun close() {
        ctcSession.close()
        refineSession?.close()
    }

    companion object {
        fun fromAssets(context: Context, env: OrtEnvironment): MayekFormerRecognizer {
            val vocab = MeeteiVocab.fromAssets(context)
            val opts = OrtSession.SessionOptions().apply {
                // 4 threads is the sweet spot for Helio G90T (2x A76 + 6x A55)
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ctcBytes = context.assets.open("models/mayekformer_ctc_int8.onnx").use { it.readBytes() }
            val ctcSession = env.createSession(ctcBytes, opts)

            val refineBytes = runCatching {
                context.assets.open("models/mayekformer_refine_int8.onnx").use { it.readBytes() }
            }.getOrNull()
            val refineSession = refineBytes?.let { env.createSession(it, opts) }

            return MayekFormerRecognizer(env, vocab, ctcSession, refineSession)
        }
    }
}
