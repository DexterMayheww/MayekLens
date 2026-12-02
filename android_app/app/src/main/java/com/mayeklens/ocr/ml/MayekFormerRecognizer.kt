package com.mayeklens.ocr.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * On-device INT8 MayekFormer-2D v2.1 recognizer via ONNX Runtime (`arm64-v8a` NEON).
 *
 * Supports:
 * - Fast CTC mode (`mayekformer_ctc_int8.onnx`): ~150-300 ms/line on Redmi Note 8 Pro (Helio G90T)
 * - Ultra Refine mode (`mayekformer_refine_int8.onnx`, optional): iterative bidirectional OrthoRefine-2D
 *   refinement on low-confidence tokens (`conf < 0.85`).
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

    private fun selectBucketWidth(scaledW: Int): Int {
        for (b in vocab.widthBuckets) {
            if (scaledW <= b) return b
        }
        return vocab.widthBuckets.last()
    }

    /** Aspect-preserving resize to H=64, right-padded with white to nearest bucket, normalized to [-1, 1]. */
    private fun preprocessLine(crop: Bitmap): Pair<FloatArray, Int> {
        val targetH = vocab.imgHeight
        val maxW = vocab.widthBuckets.last()
        val scale = targetH.toFloat() / max(crop.height, 1)
        val scaledW = min(maxW, max(16, (crop.width * scale).roundToInt()))
        val bucketW = selectBucketWidth(scaledW)

        val resized = Bitmap.createScaledBitmap(crop, scaledW, targetH, true)
        val canvasBmp = Bitmap.createBitmap(bucketW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBmp)
        canvas.drawColor(Color.WHITE)
        canvas.drawBitmap(resized, 0f, 0f, null)
        if (resized !== crop) resized.recycle()

        val pixels = IntArray(bucketW * targetH)
        canvasBmp.getPixels(pixels, 0, bucketW, 0, 0, bucketW, targetH)
        canvasBmp.recycle()

        val plane = bucketW * targetH
        val chw = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val px = pixels[i]
            chw[i] = (((px ushr 16) and 0xFF) / 255f - 0.5f) / 0.5f
            chw[plane + i] = (((px ushr 8) and 0xFF) / 255f - 0.5f) / 0.5f
            chw[2 * plane + i] = ((px and 0xFF) / 255f - 0.5f) / 0.5f
        }
        return chw to bucketW
    }

    fun recognizeLine(
        crop: Bitmap,
        useUltraRefine: Boolean = false,
        confThreshold: Float = 0.85f,
        maxPasses: Int = 2,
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
