package com.mayeklens.ocr.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin PP-OCRv3/v4 Mobile DBNet ONNX text-line detector (ZERO OpenCV dependency!).
 *
 * Phase 2.1 parity-verified pipeline (`scripts/verify_mobile_pipeline.py`):
 * 1. BGR ImageNet normalization matching RapidOCR / PaddleOCR `ch_PP-OCRv3_det_infer.onnx`.
 * 2. 2x2 morphological dilation + fast 4-connected BFS component extraction + symmetric unclip.
 * 3. Pre-recognition horizontal line merging (`mergeBoxesIntoLines`) + sub-glyph island absorption.
 * 4. Neighbor-safe Meetei Mayek diacritic headroom (`padTop = 0.25*h`, `padBot = 0.22*h`) so high
 *    *Nung* (ꯪ) and bottom *Apun* (꯭) bars are never clipped without bleeding into adjacent lines.
 */
class DbNetDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession?,
) {
    private val inputName: String? = session?.inputNames?.firstOrNull()

    fun detectBoxes(
        bitmap: Bitmap,
        maxSide: Int = 960,
        probThresh: Float = 0.28f,
        boxThresh: Float = 0.45f,
    ): List<TextBox> {
        val sess = session ?: return listOf(TextBox(0, 0, bitmap.width, bitmap.height))
        val inName = inputName ?: return listOf(TextBox(0, 0, bitmap.width, bitmap.height))

        val origW = bitmap.width
        val origH = bitmap.height
        if (origW < 8 || origH < 8) return emptyList()

        // Resize preserving aspect ratio, snapped to multiples of 32
        val scale = if (max(origW, origH) > maxSide) maxSide.toFloat() / max(origW, origH) else 1f
        val dstW = max(32, (ceil((origW * scale) / 32.0) * 32).toInt())
        val dstH = max(32, (ceil((origH * scale) / 32.0) * 32).toInt())
        val resized = if (dstW == origW && dstH == origH) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, dstW, dstH, true)
        }

        val pixels = IntArray(dstW * dstH)
        resized.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)
        if (resized !== bitmap) resized.recycle()

        // RapidOCR / PaddleOCR DBNet expects BGR channel order normalized with ImageNet mean/std
        val planeSize = dstW * dstH
        val floatData = FloatArray(3 * planeSize)
        val mean0 = 0.485f
        val mean1 = 0.456f
        val mean2 = 0.406f
        val invStd0 = 1f / 0.229f
        val invStd1 = 1f / 0.224f
        val invStd2 = 1f / 0.225f

        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = ((px ushr 16) and 0xFF) / 255f
            val g = ((px ushr 8) and 0xFF) / 255f
            val b = (px and 0xFF) / 255f
            floatData[i] = (b - mean0) * invStd0
            floatData[planeSize + i] = (g - mean1) * invStd1
            floatData[2 * planeSize + i] = (r - mean2) * invStd2
        }

        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(floatData),
            longArrayOf(1L, 3L, dstH.toLong(), dstW.toLong()),
        )

        val probMap: FloatArray
        val mapH: Int
        val mapW: Int
        tensor.use { t ->
            sess.run(mapOf(inName to t)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val shape = outTensor.info.shape
                mapH = shape[shape.size - 2].toInt()
                mapW = shape[shape.size - 1].toInt()
                val buf = outTensor.floatBuffer
                buf.rewind()
                probMap = FloatArray(mapH * mapW)
                buf.get(probMap)
            }
        }

        val rawBoxes = extractBoxesFromProbMap(
            probMap = probMap,
            mapW = mapW,
            mapH = mapH,
            origW = origW,
            origH = origH,
            probThresh = probThresh,
            boxThresh = boxThresh,
        )

        // Fallback: if user cropped tightly around a single line and DBNet returns empty, treat whole crop as 1 line
        if (rawBoxes.isEmpty() && origW >= 24 && origH >= 16) {
            return listOf(TextBox(0, 0, origW, origH))
        }
        val merged = mergeBoxesIntoLines(rawBoxes)
        return applyMeeteiHeadroom(merged, origW, origH)
    }

    private fun extractBoxesFromProbMap(
        probMap: FloatArray,
        mapW: Int,
        mapH: Int,
        origW: Int,
        origH: Int,
        probThresh: Float,
        boxThresh: Float,
    ): List<TextBox> {
        val total = mapW * mapH
        // 2x2 morphological dilation matching RapidOCR `use_dilation=True` (bridges 1px char gaps)
        val fg = BooleanArray(total)
        for (y in 0 until mapH) {
            val rowOff = y * mapW
            val hasNextY = y + 1 < mapH
            for (x in 0 until mapW) {
                val idx = rowOff + x
                val hasNextX = x + 1 < mapW
                fg[idx] = probMap[idx] >= probThresh ||
                    (hasNextX && probMap[idx + 1] >= probThresh) ||
                    (hasNextY && probMap[idx + mapW] >= probThresh) ||
                    (hasNextX && hasNextY && probMap[idx + mapW + 1] >= probThresh)
            }
        }

        val visited = BooleanArray(total)
        val queue = IntArray(total)
        val boxes = ArrayList<TextBox>()

        val sx = origW.toFloat() / mapW
        val sy = origH.toFloat() / mapH

        for (y in 0 until mapH) {
            val rowOff = y * mapW
            for (x in 0 until mapW) {
                val startIdx = rowOff + x
                if (visited[startIdx] || !fg[startIdx]) continue

                var head = 0
                var tail = 0
                queue[tail++] = startIdx
                visited[startIdx] = true

                var minX = x
                var maxX = x
                var minY = y
                var maxY = y
                var scoreSum = 0f
                var count = 0

                while (head < tail) {
                    val cur = queue[head++]
                    val cy = cur / mapW
                    val cx = cur - cy * mapW
                    scoreSum += probMap[cur]
                    count++
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (cx > 0) {
                        val nb = cur - 1
                        if (!visited[nb] && fg[nb]) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cx + 1 < mapW) {
                        val nb = cur + 1
                        if (!visited[nb] && fg[nb]) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cy > 0) {
                        val nb = cur - mapW
                        if (!visited[nb] && fg[nb]) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cy + 1 < mapH) {
                        val nb = cur + mapW
                        if (!visited[nb] && fg[nb]) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                }

                if (count < 12) continue
                val meanScore = scoreSum / count
                if (meanScore < boxThresh) continue

                // Symmetric DBNet unclip expansion in map coordinates (preserves bottom strokes & Apun)
                val bw = (maxX - minX + 1).toFloat()
                val bh = (maxY - minY + 1).toFloat()
                if (bw < 3f || bh < 3f) continue
                val expand = (bw * bh * 1.55f) / (2f * (bw + bh))

                val ox0 = max(0, ((minX - expand * 0.95f) * sx).roundToInt())
                val ox1 = min(origW, ((maxX + 1 + expand * 0.95f) * sx).roundToInt())
                val oy0 = max(0, ((minY - expand * 1.05f) * sy).roundToInt())
                val oy1 = min(origH, ((maxY + 1 + expand * 1.05f) * sy).roundToInt())

                if (ox1 - ox0 >= 8 && oy1 - oy0 >= 8) {
                    boxes.add(TextBox(ox0, oy0, ox1, oy1))
                }
            }
        }
        return boxes
    }

    fun close() {
        session?.close()
    }

    companion object {
        private fun medianFloat(values: List<Float>): Float {
            if (values.isEmpty()) return 0f
            val s = values.sorted()
            val m = s.size / 2
            return if (s.size % 2 == 1) s[m] else 0.5f * (s[m - 1] + s[m])
        }

        /**
         * Merge horizontally adjacent / overlapping DBNet word fragments on the same visual row
         * BEFORE cropping for MayekFormer, and absorb tiny sub-glyph / diacritic islands contained
         * inside larger full-line boxes.
         */
        fun mergeBoxesIntoLines(
            rawBoxes: List<TextBox>,
            maxPaddedAspect: Float = 17.0f,
            maxGapRatio: Float = 1.85f,
        ): List<TextBox> {
            if (rawBoxes.size <= 1) return rawBoxes

            // Cluster boxes into visual rows (tallest first so tiny diacritic islands don't anchor rows)
            val ordered = rawBoxes.sortedWith(
                compareByDescending<TextBox> { it.height }
                    .thenBy { it.yCenter }
                    .thenBy { it.x0 }
            )
            val rows = ArrayList<MutableList<TextBox>>()
            for (box in ordered) {
                var bestRow: MutableList<TextBox>? = null
                var bestDist = Float.POSITIVE_INFINITY
                for (row in rows) {
                    val refY = row.map { it.yCenter }.average().toFloat()
                    val refH = medianFloat(row.map { it.height.toFloat() })
                    val minH = min(refH, box.height.toFloat())
                    val maxH = max(refH, box.height.toFloat())
                    if (maxH > 2.1f * max(1f, minH)) continue
                    val dy = abs(box.yCenter - refY)
                    if (dy <= 0.55f * maxH && dy < bestDist) {
                        bestDist = dy
                        bestRow = row
                    }
                }
                if (bestRow != null) {
                    bestRow.add(box)
                } else {
                    rows.add(mutableListOf(box))
                }
            }

            rows.sortBy { r -> r.map { it.yCenter }.average() }
            val merged = ArrayList<TextBox>(rows.size)
            for (row in rows) {
                row.sortBy { it.x0 }
                var cur = row[0]
                for (i in 1 until row.size) {
                    val nxt = row[i]
                    val gapX = nxt.x0 - cur.x1
                    val refH = min(cur.height, nxt.height)
                    val uX0 = min(cur.x0, nxt.x0)
                    val uY0 = min(cur.y0, nxt.y0)
                    val uX1 = max(cur.x1, nxt.x1)
                    val uY1 = max(cur.y1, nxt.y1)
                    val uH = max(1, uY1 - uY0)
                    val estPaddedH = uH + max(7, (uH * 0.25f).toInt()) + max(6, (uH * 0.22f).toInt())
                    val paddedAspect = max(1, uX1 - uX0).toFloat() / estPaddedH.toFloat()
                    val isOverlapping = gapX <= 0.30f * refH
                    if (isOverlapping || (gapX <= maxGapRatio * refH && paddedAspect <= maxPaddedAspect)) {
                        cur = TextBox(uX0, uY0, uX1, uY1)
                    } else {
                        merged.add(cur)
                        cur = nxt
                    }
                }
                merged.add(cur)
            }

            // Absorb tiny diacritic / single-glyph islands overlapping >= 45% with a larger line box
            val byArea = merged.sortedByDescending { it.area }
            val kept = ArrayList<TextBox>(byArea.size)
            for (box in byArea) {
                var absorbed = false
                for (i in kept.indices) {
                    val big = kept[i]
                    val interW = max(0, min(box.x1, big.x1) - max(box.x0, big.x0))
                    val interH = max(0, min(box.y1, big.y1) - max(box.y0, big.y0))
                    val inter = interW * interH
                    if (inter >= 0.45f * box.area) {
                        val unionH = max(box.y1, big.y1) - min(box.y0, big.y0)
                        if (box.height <= 0.85f * big.height && unionH <= 1.55f * big.height) {
                            kept[i] = TextBox(
                                x0 = min(big.x0, box.x0),
                                y0 = min(big.y0, box.y0),
                                x1 = max(big.x1, box.x1),
                                y1 = max(big.y1, box.y1),
                            )
                        }
                        absorbed = true
                        break
                    }
                }
                if (!absorbed) kept.add(box)
            }

            return kept.sortedWith(compareBy<TextBox> { it.yCenter }.thenBy { it.x0 })
        }

        /**
         * Apply generous Meetei Mayek diacritic headroom (`Nung` ꯪ + `Apun` ꯭) while preventing
         * vertical padding from bleeding into tightly stacked adjacent lines.
         */
        fun applyMeeteiHeadroom(boxes: List<TextBox>, origW: Int, origH: Int): List<TextBox> {
            if (boxes.isEmpty()) return emptyList()
            val x0s = IntArray(boxes.size)
            val y0s = IntArray(boxes.size)
            val x1s = IntArray(boxes.size)
            val y1s = IntArray(boxes.size)

            for (i in boxes.indices) {
                val b = boxes[i]
                val lineH = max(1, b.height)
                val padTop = max(7, (lineH * 0.25f).toInt())
                val padBot = max(6, (lineH * 0.22f).toInt())
                val padSide = max(6, (lineH * 0.18f).toInt())
                x0s[i] = max(0, b.x0 - padSide)
                y0s[i] = max(0, b.y0 - padTop)
                x1s[i] = min(origW, b.x1 + padSide)
                y1s[i] = min(origH, b.y1 + padBot)
            }

            for (i in boxes.indices) {
                for (j in i + 1 until boxes.size) {
                    val a = boxes[i]
                    val b = boxes[j]
                    val hInter = min(a.x1, b.x1) - max(a.x0, b.x0)
                    if (hInter < 0.25f * min(a.width, b.width)) continue
                    val upperIdx: Int
                    val lowerIdx: Int
                    val upperRaw: TextBox
                    val lowerRaw: TextBox
                    if (a.yCenter <= b.yCenter) {
                        upperIdx = i; lowerIdx = j; upperRaw = a; lowerRaw = b
                    } else {
                        upperIdx = j; lowerIdx = i; upperRaw = b; lowerRaw = a
                    }
                    if (lowerRaw.y0 >= upperRaw.y1) {
                        val midY = (upperRaw.y1 + lowerRaw.y0) / 2
                        y1s[upperIdx] = max(upperRaw.y1, min(y1s[upperIdx], midY + 2))
                        y0s[lowerIdx] = min(lowerRaw.y0, max(y0s[lowerIdx], midY - 2))
                    }
                }
            }

            val out = ArrayList<TextBox>(boxes.size)
            for (i in boxes.indices) {
                if (x1s[i] - x0s[i] >= 10 && y1s[i] - y0s[i] >= 10) {
                    out.add(TextBox(x0s[i], y0s[i], x1s[i], y1s[i]))
                }
            }
            return out
        }

        fun fromAssets(
            context: Context,
            env: OrtEnvironment,
            assetPath: String = "models/dbnet_ppocrv4_int8.onnx",
        ): DbNetDetector {
            val bytes = runCatching {
                context.assets.open(assetPath).use { it.readBytes() }
            }.getOrNull()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val session = bytes?.let { env.createSession(it, opts) }
            return DbNetDetector(env, session)
        }
    }
}
