package com.mayeklens.ocr.ml

import android.graphics.Bitmap
import android.graphics.Matrix
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

enum class OrientationMode(val label: String, val fixedDegrees: Int?) {
    AUTO("Auto", null),
    DEG_0("0°", 0),
    DEG_90("90°", 90),
    DEG_180("180°", 180),
    DEG_270("270°", 270);

    companion object {
        fun fromKey(key: String?): OrientationMode =
            entries.firstOrNull { it.name == key } ?: AUTO
    }
}

/**
 * Fast-path Kotlin port of `src/mayek_ocr/orientation.py` (Phase 2.1 tuned for mobile latency):
 * - Probes top-2 largest merged lines at 0° and caches their Fast-CTC predictions for reuse in `OcrEngine`.
 * - Immediately exits on confident upright horizontal text (`aspect >= 1.25`, `conf >= 0.86`,
 *   `letterRatio >= 0.60`), skipping 180° / 90° / 270° completely (0 wasted model calls!).
 * - Skips 90° / 270° whenever boxes are clearly horizontal (`aspect >= 1.25`), only checking 180°
 *   via zero-detector box mirroring when 0° confidence is weak.
 */
object OrientationDetector {

    data class OrientedInput(
        val bitmap: Bitmap,
        val boxes: List<TextBox>,
        val angleDeg: Int,
        val ownsBitmap: Boolean,
        val cachedPredictions: Map<TextBox, MayekFormerRecognizer.LinePrediction> = emptyMap(),
    )

    private data class CandidateEval(
        val score: Double,
        val meanConf: Double,
        val meeteiChars: Int,
        val letterRatio: Double,
        val cachedPreds: Map<TextBox, MayekFormerRecognizer.LinePrediction>,
    )

    fun rotateBitmapCw(source: Bitmap, angleDeg: Int): Bitmap {
        val deg = ((angleDeg % 360) + 360) % 360
        if (deg == 0) return source
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, m, true)
    }

    fun mirrorBoxes180(boxes: List<TextBox>, imgW: Int, imgH: Int): List<TextBox> {
        val maxBodyCol = boxes.filter { it.columnId in 0..99 }.maxOfOrNull { it.columnId } ?: 0
        return boxes.mapNotNull { b ->
            val nx0 = max(0, imgW - b.x1)
            val ny0 = max(0, imgH - b.y1)
            val nx1 = min(imgW, imgW - b.x0)
            val ny1 = min(imgH, imgH - b.y0)
            val mirroredCol = when {
                b.columnId < 0 -> 100
                b.columnId >= 100 -> -1
                maxBodyCol > 0 -> maxBodyCol - b.columnId
                else -> 0
            }
            if (nx1 > nx0 && ny1 > ny0) TextBox(nx0, ny0, nx1, ny1, columnId = mirroredCol) else null
        }.sortedWith(compareBy<TextBox> { it.columnId }.thenBy { it.yCenter }.thenBy { it.x0 })
    }

    private fun medianAspect(boxes: List<TextBox>): Float {
        if (boxes.isEmpty()) return 1f
        val ratios = boxes.map { it.width.toFloat() / max(1, it.height) }.sorted()
        val m = ratios.size / 2
        return if (ratios.size % 2 == 1) ratios[m] else 0.5f * (ratios[m - 1] + ratios[m])
    }

    private fun selectProbeBoxes(boxes: List<TextBox>, maxCrops: Int = 2): List<TextBox> =
        if (boxes.size <= maxCrops) boxes else boxes.sortedByDescending { it.area }.take(maxCrops)

    private fun evaluateCandidate(
        bitmap: Bitmap,
        boxes: List<TextBox>,
        recognizer: MayekFormerRecognizer,
    ): CandidateEval {
        if (boxes.isEmpty()) return CandidateEval(0.0, 0.0, 0, 0.0, emptyMap())
        val probes = selectProbeBoxes(boxes, maxCrops = 2)
        val cache = HashMap<TextBox, MayekFormerRecognizer.LinePrediction>(probes.size)
        var meeteiChars = 0
        var meeteiLetters = 0
        var nonSpace = 0
        var totalWeight = 0
        var confSum = 0.0

        for (box in probes) {
            val crop = safeCrop(bitmap, box) ?: continue
            val pred = try {
                recognizer.recognizeLine(crop, useUltraRefine = false)
            } finally {
                if (crop !== bitmap) crop.recycle()
            }
            cache[box] = pred
            val cleaned = pred.text.trim()
            if (cleaned.isEmpty()) continue
            val mCnt = MeeteiVocab.countMeeteiChars(cleaned)
            val lCnt = MeeteiVocab.countMeeteiLetters(cleaned)
            val nsCnt = cleaned.count { !it.isWhitespace() }
            meeteiChars += mCnt
            meeteiLetters += lCnt
            nonSpace += nsCnt
            val w = max(mCnt, 1)
            confSum += pred.confidence.toDouble() * w
            totalWeight += w
        }

        if (totalWeight == 0) return CandidateEval(0.0, 0.0, 0, 0.0, cache)
        val meanConf = confSum / totalWeight
        val letterRatio = meeteiLetters.toDouble() / max(nonSpace, 1)
        val aspect = medianAspect(boxes)
        val horizFactor = when {
            aspect >= 0.95f -> 1.0
            aspect >= 0.70f -> 0.72
            else -> 0.45
        }
        val purityFactor = 0.45 + 0.55 * letterRatio
        val score = if (meeteiChars > 0) {
            max(meanConf, 0.0).pow(2.0) *
                ln(1.0 + meeteiLetters + 0.35 * (meeteiChars - meeteiLetters)) *
                horizFactor * purityFactor
        } else {
            0.12 * max(meanConf, 0.0).pow(2.0) * ln(1.0 + nonSpace) * horizFactor
        }
        return CandidateEval(score, meanConf, meeteiChars, letterRatio, cache)
    }

    fun safeCrop(bitmap: Bitmap, box: TextBox): Bitmap? {
        val x0 = max(0, min(box.x0, bitmap.width - 1))
        val y0 = max(0, min(box.y0, bitmap.height - 1))
        val x1 = max(x0 + 1, min(box.x1, bitmap.width))
        val y1 = max(y0 + 1, min(box.y1, bitmap.height))
        if (x1 - x0 < 4 || y1 - y0 < 4) return null
        return Bitmap.createBitmap(bitmap, x0, y0, x1 - x0, y1 - y0)
    }

    fun detectAndOrient(
        source: Bitmap,
        mode: OrientationMode,
        detector: DbNetDetector,
        recognizer: MayekFormerRecognizer,
    ): OrientedInput {
        val fixed = mode.fixedDegrees
        if (fixed != null) {
            val rotated = rotateBitmapCw(source, fixed)
            val boxes = detector.detectBoxes(rotated)
            return OrientedInput(rotated, boxes, fixed, ownsBitmap = (rotated !== source))
        }

        // Stage 1: Detect at 0°
        val boxes0 = detector.detectBoxes(source)
        if (boxes0.isEmpty()) {
            return OrientedInput(source, emptyList(), 0, ownsBitmap = false)
        }
        val aspect0 = medianAspect(boxes0)

        var bestBmp: Bitmap = source
        var bestBoxes: List<TextBox> = boxes0
        var bestAngle = 0
        var bestEval = CandidateEval(0.0, 0.0, 0, 0.0, emptyMap())

        if (aspect0 >= 0.85f) {
            // Probe top-2 largest merged lines at 0°
            val eval0 = evaluateCandidate(source, boxes0, recognizer)
            bestEval = eval0

            // Fast-path upright exit: skip 180°, 90°, 270° completely when 0° is clearly upright Meetei Mayek
            if (aspect0 >= 1.25f && eval0.meeteiChars >= 4 && eval0.meanConf >= 0.86 && eval0.letterRatio >= 0.60) {
                return OrientedInput(
                    bitmap = source,
                    boxes = boxes0,
                    angleDeg = 0,
                    ownsBitmap = false,
                    cachedPredictions = eval0.cachedPreds,
                )
            }

            // Pair A: check 180° via zero-detector box mirroring
            val bmp180 = rotateBitmapCw(source, 180)
            val boxes180 = mirrorBoxes180(boxes0, source.width, source.height)
            val eval180 = evaluateCandidate(bmp180, boxes180, recognizer)

            if (eval180.score > eval0.score * 1.06) {
                bestBmp = bmp180
                bestBoxes = boxes180
                bestAngle = 180
                bestEval = eval180
            } else {
                bmp180.recycle()
            }

            // Skip sideways 90°/270° whenever text lines are clearly horizontal
            if (aspect0 >= 1.25f || (aspect0 >= 1.05f && bestEval.score >= 1.0)) {
                return OrientedInput(
                    bitmap = bestBmp,
                    boxes = bestBoxes,
                    angleDeg = bestAngle,
                    ownsBitmap = (bestBmp !== source),
                    cachedPredictions = bestEval.cachedPreds,
                )
            }
        }

        // Stage 2: Check sideways 90° vs 270° only when boxes are vertical/square or horizontal confidence failed
        val bmp90 = rotateBitmapCw(source, 90)
        val boxes90 = detector.detectBoxes(bmp90)
        val eval90 = evaluateCandidate(bmp90, boxes90, recognizer)

        val bmp270 = rotateBitmapCw(source, 270)
        val boxes270 = mirrorBoxes180(boxes90, bmp90.width, bmp90.height)
        val eval270 = evaluateCandidate(bmp270, boxes270, recognizer)

        val sideBestScore = max(eval90.score, eval270.score)
        if (sideBestScore > bestEval.score * 1.05) {
            if (bestBmp !== source) bestBmp.recycle()
            if (eval270.score > eval90.score) {
                bmp90.recycle()
                bestBmp = bmp270
                bestBoxes = boxes270
                bestAngle = 270
                bestEval = eval270
            } else {
                bmp270.recycle()
                bestBmp = bmp90
                bestBoxes = boxes90
                bestAngle = 90
                bestEval = eval90
            }
        } else {
            bmp90.recycle()
            bmp270.recycle()
        }

        return OrientedInput(
            bitmap = bestBmp,
            boxes = bestBoxes,
            angleDeg = bestAngle,
            ownsBitmap = (bestBmp !== source),
            cachedPredictions = bestEval.cachedPreds,
        )
    }
}
