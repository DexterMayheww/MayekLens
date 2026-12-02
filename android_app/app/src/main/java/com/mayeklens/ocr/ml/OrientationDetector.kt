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
 * Exact Kotlin port of `src/mayek_ocr/orientation.py`:
 * - Geometric box aspect-ratio check (horizontal > 1.0 vs vertical < 1.0)
 * - Fast-CTC confidence + Meetei letter-purity scoring on top-3 largest crops
 * - Zero-detector 180° box mirroring to disambiguate upright vs upside-down in ~20-40 ms.
 */
object OrientationDetector {

    data class OrientedInput(
        val bitmap: Bitmap,
        val boxes: List<TextBox>,
        val angleDeg: Int,
        val ownsBitmap: Boolean,
    )

    fun rotateBitmapCw(source: Bitmap, angleDeg: Int): Bitmap {
        val deg = ((angleDeg % 360) + 360) % 360
        if (deg == 0) return source
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, m, true)
    }

    fun mirrorBoxes180(boxes: List<TextBox>, imgW: Int, imgH: Int): List<TextBox> {
        return boxes.mapNotNull { b ->
            val nx0 = max(0, imgW - b.x1)
            val ny0 = max(0, imgH - b.y1)
            val nx1 = min(imgW, imgW - b.x0)
            val ny1 = min(imgH, imgH - b.y0)
            if (nx1 > nx0 && ny1 > ny0) TextBox(nx0, ny0, nx1, ny1) else null
        }.sortedWith(compareBy<TextBox> { it.y0 / 24 }.thenBy { it.x0 })
    }

    private fun medianAspect(boxes: List<TextBox>): Float {
        if (boxes.isEmpty()) return 1f
        val ratios = boxes.map { it.width.toFloat() / max(1, it.height) }.sorted()
        val m = ratios.size / 2
        return if (ratios.size % 2 == 1) ratios[m] else 0.5f * (ratios[m - 1] + ratios[m])
    }

    private fun selectProbeBoxes(boxes: List<TextBox>, maxCrops: Int = 3): List<TextBox> =
        if (boxes.size <= maxCrops) boxes else boxes.sortedByDescending { it.area }.take(maxCrops)

    private fun scoreCandidate(
        bitmap: Bitmap,
        boxes: List<TextBox>,
        recognizer: MayekFormerRecognizer,
    ): Double {
        if (boxes.isEmpty()) return 0.0
        val probes = selectProbeBoxes(boxes, maxCrops = 3)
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

        if (totalWeight == 0) return 0.0
        val meanConf = confSum / totalWeight
        val letterRatio = meeteiLetters.toDouble() / max(nonSpace, 1)
        val aspect = medianAspect(boxes)
        val horizFactor = when {
            aspect >= 0.95f -> 1.0
            aspect >= 0.70f -> 0.72
            else -> 0.45
        }
        val purityFactor = 0.45 + 0.55 * letterRatio
        return if (meeteiChars > 0) {
            max(meanConf, 0.0).pow(2.0) *
                ln(1.0 + meeteiLetters + 0.35 * (meeteiChars - meeteiLetters)) *
                horizFactor * purityFactor
        } else {
            0.12 * max(meanConf, 0.0).pow(2.0) * ln(1.0 + nonSpace) * horizFactor
        }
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

        // Stage 1: Detect at 0° and inspect box aspect ratios
        val boxes0 = detector.detectBoxes(source)
        val aspect0 = medianAspect(boxes0)

        // Pair A: 0° vs 180° (zero-detector 180° mirroring)
        val score0 = scoreCandidate(source, boxes0, recognizer)
        val bmp180 = rotateBitmapCw(source, 180)
        val boxes180 = mirrorBoxes180(boxes0, source.width, source.height)
        val score180 = scoreCandidate(bmp180, boxes180, recognizer)

        var bestBmp = if (score180 > score0 * 1.06) bmp180 else source
        var bestBoxes = if (bestBmp === bmp180) boxes180 else boxes0
        var bestAngle = if (bestBmp === bmp180) 180 else 0
        var bestScore = max(score0, score180)
        if (bestBmp !== bmp180) bmp180.recycle()

        // Fast early exit when clearly horizontal & high-confidence upright text
        if (aspect0 >= 1.15f && bestScore >= 1.15) {
            return OrientedInput(bestBmp, bestBoxes, bestAngle, ownsBitmap = (bestBmp !== source))
        }

        // Stage 2: Check sideways 90° vs 270° if aspect suggests vertical or confidence is weak
        val bmp90 = rotateBitmapCw(source, 90)
        val boxes90 = detector.detectBoxes(bmp90)
        val score90 = scoreCandidate(bmp90, boxes90, recognizer)

        val bmp270 = rotateBitmapCw(source, 270)
        val boxes270 = mirrorBoxes180(boxes90, bmp90.width, bmp90.height)
        val score270 = scoreCandidate(bmp270, boxes270, recognizer)

        val sideBestScore = max(score90, score270)
        if (sideBestScore > bestScore * 1.05) {
            if (bestBmp !== source) bestBmp.recycle()
            if (score270 > score90) {
                bmp90.recycle()
                bestBmp = bmp270
                bestBoxes = boxes270
                bestAngle = 270
            } else {
                bmp270.recycle()
                bestBmp = bmp90
                bestBoxes = boxes90
                bestAngle = 90
            }
        } else {
            bmp90.recycle()
            bmp270.recycle()
        }

        return OrientedInput(bestBmp, bestBoxes, bestAngle, ownsBitmap = (bestBmp !== source))
    }
}
