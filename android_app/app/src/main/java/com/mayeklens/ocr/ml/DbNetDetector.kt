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

        // RapidOCR / PaddleOCR DBNet expects BGR channel order normalized with ImageNet mean/std.
        // Simultaneously capture grayscale luminance for zero-cost pixel vertical-gutter detection.
        val planeSize = dstW * dstH
        val floatData = FloatArray(3 * planeSize)
        val grayDst = FloatArray(planeSize)
        val mean0 = 0.485f
        val mean1 = 0.456f
        val mean2 = 0.406f
        val invStd0 = 1f / 0.229f
        val invStd1 = 1f / 0.224f
        val invStd2 = 1f / 0.225f

        for (i in 0 until planeSize) {
            val px = pixels[i]
            val ri = (px ushr 16) and 0xFF
            val gi = (px ushr 8) and 0xFF
            val bi = px and 0xFF
            grayDst[i] = 0.299f * ri + 0.587f * gi + 0.114f * bi
            val r = ri / 255f
            val g = gi / 255f
            val b = bi / 255f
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

        val grayMap = if (mapW == dstW && mapH == dstH) {
            grayDst
        } else {
            resampleGrayNearest(grayDst, dstW, dstH, mapW, mapH)
        }

        val (rawBoxes, guttersOrig) = extractBoxesFromProbMap(
            probMap = probMap,
            grayMap = grayMap,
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
        return segmentColumnsAndMergeLines(rawBoxes, origW, origH, guttersOrig)
    }

    private fun extractBoxesFromProbMap(
        probMap: FloatArray,
        grayMap: FloatArray,
        mapW: Int,
        mapH: Int,
        origW: Int,
        origH: Int,
        probThresh: Float,
        boxThresh: Float,
    ): Pair<List<TextBox>, List<Pair<Int, Int>>> {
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

        val sx = origW.toFloat() / mapW
        val sy = origH.toFloat() / mapH

        // Phase 2.2: Pixel-based vertical gutter detection & row-aware carving BEFORE BFS so multi-column
        // newspapers never merge across column gutters while full-width headlines stay intact!
        val ink = computeLocalInkMap(grayMap, mapW, mapH)
        val guttersMap = detectVerticalGutters(ink, fg, mapW, mapH)
        val guttersOrig = if (guttersMap.isNotEmpty()) {
            carveGuttersInFg(fg, ink, guttersMap, mapW, mapH)
            guttersMap.map { (g0, g1) -> (g0 * sx).roundToInt() to (g1 * sx).roundToInt() }
        } else {
            emptyList()
        }

        val visited = BooleanArray(total)
        val queue = IntArray(total)
        val boxes = ArrayList<TextBox>()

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
        return boxes to guttersOrig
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
         * Apply generous Meetei Mayek diacritic headroom (`Nung` ꯪ + `Unap` ꯨ + `Apun` ꯭) while preventing
         * vertical padding from bleeding into tightly stacked adjacent lines (zero core clipping).
         */
        fun applyMeeteiHeadroom(
            boxes: List<TextBox>,
            origW: Int,
            origH: Int,
            colBounds: Pair<Int, Int>? = null,
        ): List<TextBox> {
            if (boxes.isEmpty()) return emptyList()
            val minXBound = colBounds?.first ?: 0
            val maxXBound = colBounds?.second ?: origW
            val x0s = IntArray(boxes.size)
            val y0s = IntArray(boxes.size)
            val x1s = IntArray(boxes.size)
            val y1s = IntArray(boxes.size)

            for (i in boxes.indices) {
                val b = boxes[i]
                val lineH = max(1, b.height)
                val padTop = max(7, (lineH * 0.24f).toInt())
                val padBot = max(7, (lineH * 0.28f).toInt())
                val padSide = max(6, (lineH * 0.16f).toInt())
                x0s[i] = max(minXBound, b.x0 - padSide)
                y0s[i] = max(0, b.y0 - padTop)
                x1s[i] = min(maxXBound, b.x1 + padSide)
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
                    if (lowerRaw.yCenter <= upperRaw.yCenter + 0.45f * min(upperRaw.height, lowerRaw.height)) continue
                    if (lowerRaw.y0 >= upperRaw.y1) {
                        val midY = (upperRaw.y1 * 0.45f + lowerRaw.y0 * 0.55f).roundToInt()
                        y1s[upperIdx] = max(upperRaw.y1, min(y1s[upperIdx], midY + 2))
                        y0s[lowerIdx] = min(lowerRaw.y0, max(y0s[lowerIdx], midY - 2))
                    } else {
                        val uCap = min(origH, upperRaw.y1 + max(4, (upperRaw.height * 0.12f).toInt()))
                        val lCap = max(0, lowerRaw.y0 - max(4, (lowerRaw.height * 0.08f).toInt()))
                        y1s[upperIdx] = min(y1s[upperIdx], uCap)
                        y0s[lowerIdx] = max(y0s[lowerIdx], lCap)
                    }
                }
            }

            val out = ArrayList<TextBox>(boxes.size)
            for (i in boxes.indices) {
                if (x1s[i] - x0s[i] >= 10 && y1s[i] - y0s[i] >= 10) {
                    out.add(TextBox(x0s[i], y0s[i], x1s[i], y1s[i], columnId = boxes[i].columnId))
                }
            }
            return out
        }

        private fun resampleGrayNearest(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
            val out = FloatArray(dstW * dstH)
            val sx = srcW.toFloat() / dstW
            val sy = srcH.toFloat() / dstH
            for (y in 0 until dstH) {
                val srcRow = min(srcH - 1, (y * sy).toInt()) * srcW
                val dstRow = y * dstW
                for (x in 0 until dstW) {
                    out[dstRow + x] = src[srcRow + min(srcW - 1, (x * sx).toInt())]
                }
            }
            return out
        }

        /**
         * Pure-Kotlin O(W*H) 2D integral-image box-mean background subtraction (zero OpenCV).
         * Detects ink pixels equally on light newsprint and dark-mode UI.
         */
        fun computeLocalInkMap(gray: FloatArray, w: Int, h: Int): BooleanArray {
            val total = w * h
            val ink = BooleanArray(total)
            if (w < 8 || h < 8) return ink

            val radius = max(10, (min(w, h) * 0.045f).roundToInt())
            val stride = w + 1
            val integ = DoubleArray((h + 1) * stride)
            for (y in 0 until h) {
                var rowSum = 0.0
                val srcRow = y * w
                val curRow = (y + 1) * stride
                val prevRow = y * stride
                for (x in 0 until w) {
                    rowSum += gray[srcRow + x].toDouble()
                    integ[curRow + x + 1] = integ[prevRow + x + 1] + rowSum
                }
            }

            val diff = FloatArray(total)
            val sampleCap = ((h + 1) / 2) * ((w + 1) / 2)
            val samples = FloatArray(sampleCap)
            var sCount = 0

            for (y in 0 until h) {
                val y0 = max(0, y - radius)
                val y1 = min(h, y + radius + 1)
                val dy = y1 - y0
                val r0 = y0 * stride
                val r1 = y1 * stride
                val rowOff = y * w
                val sampleRow = (y and 1) == 0
                for (x in 0 until w) {
                    val x0 = max(0, x - radius)
                    val x1 = min(w, x + radius + 1)
                    val area = (dy * (x1 - x0)).toDouble()
                    val sum = integ[r1 + x1] - integ[r0 + x1] - integ[r1 + x0] + integ[r0 + x0]
                    val d = abs(gray[rowOff + x] - (sum / max(1.0, area)).toFloat())
                    diff[rowOff + x] = d
                    if (sampleRow && (x and 1) == 0 && sCount < sampleCap) {
                        samples[sCount++] = d
                    }
                }
            }

            if (sCount == 0) return ink
            samples.sort(0, sCount)
            val p95 = samples[((sCount - 1) * 95) / 100]
            val thresh = max(20f, min(42f, p95 * 0.32f))
            for (i in 0 until total) {
                ink[i] = diff[i] >= thresh
            }
            return ink
        }

        /**
         * Detect pure-background vertical column gutters in multi-column newspaper layouts.
         * Returns list of `(gx0, gx1)` intervals in map coordinates (empty for 1-column layouts).
         */
        fun detectVerticalGutters(
            ink: BooleanArray,
            fgMask: BooleanArray?,
            mapW: Int,
            mapH: Int,
        ): List<Pair<Int, Int>> {
            if (mapH < 32 || mapW < 64) return emptyList()

            var y0All = 0
            var y1All = mapH
            if (fgMask != null) {
                var firstY = -1
                var lastY = -1
                var activeRows = 0
                for (y in 0 until mapH) {
                    val rowOff = y * mapW
                    var any = false
                    for (x in 0 until mapW) {
                        if (fgMask[rowOff + x]) {
                            any = true
                            break
                        }
                    }
                    if (any) {
                        if (firstY == -1) firstY = y
                        lastY = y
                        activeRows++
                    }
                }
                if (activeRows < 20 || firstY == -1) return emptyList()
                y0All = firstY
                y1All = lastY + 1
            }

            val spanY = y1All - y0All
            if (spanY < 30) return emptyList()

            fun findInBand(by0: Int, by1: Int): List<Pair<Int, Int>> {
                val bh = by1 - by0
                if (bh < 30) return emptyList()
                val colD = FloatArray(mapW)
                for (y in by0 until by1) {
                    val rowOff = y * mapW
                    for (x in 0 until mapW) {
                        if (ink[rowOff + x]) colD[x] += 1f
                    }
                }
                val invBh = 1f / bh
                var cx0 = -1
                var cx1 = -1
                var activeCols = 0
                for (x in 0 until mapW) {
                    colD[x] *= invBh
                    if (colD[x] > 0.03f) {
                        if (cx0 == -1) cx0 = x
                        cx1 = x
                        activeCols++
                    }
                }
                if (activeCols < 30 || cx0 == -1) return emptyList()
                val cspan = cx1 - cx0
                if (cspan < 40) return emptyList()

                val minGw = max(11, (cspan * 0.014f).roundToInt())
                val sx0 = cx0 + (0.14f * cspan).toInt()
                val sx1 = cx1 - (0.14f * cspan).toInt()

                val valleys = ArrayList<Pair<Int, Int>>()
                var inV = false
                var vs = 0
                for (x in sx0 until sx1) {
                    if (colD[x] <= 0.018f) {
                        if (!inV) {
                            inV = true
                            vs = x
                        }
                    } else if (inV) {
                        inV = false
                        if (x - vs >= minGw) valleys.add(vs to x)
                    }
                }
                if (inV && sx1 - vs >= minGw) valleys.add(vs to sx1)

                val activeY = BooleanArray(bh)
                var totalActiveY = 0
                for (y in by0 until by1) {
                    val rowOff = y * mapW
                    for (x in cx0 until cx1) {
                        if (ink[rowOff + x]) {
                            activeY[y - by0] = true
                            totalActiveY++
                            break
                        }
                    }
                }
                if (totalActiveY < 24) return emptyList()

                fun colValid(xStart: Int, xEnd: Int): Boolean {
                    if ((xEnd - xStart) < 0.16f * cspan || xEnd <= xStart) return false
                    var s = 0f
                    for (x in xStart until xEnd) s += colD[x]
                    if (s / (xEnd - xStart) <= 0.035f) return false
                    var colActive = 0
                    for (y in by0 until by1) {
                        if (!activeY[y - by0]) continue
                        val rowOff = y * mapW
                        for (x in xStart until xEnd) {
                            if (ink[rowOff + x]) {
                                colActive++
                                break
                            }
                        }
                    }
                    return (colActive.toFloat() / totalActiveY) >= 0.45f
                }

                val res = ArrayList<Pair<Int, Int>>()
                var prevX = cx0
                for ((vx0, vx1) in valleys) {
                    if (colValid(prevX, vx0)) {
                        res.add(vx0 to vx1)
                        prevX = vx1
                    }
                }
                if (res.isNotEmpty() && !colValid(res.last().second, cx1)) {
                    res.removeAt(res.lastIndex)
                }
                return res
            }

            var best = emptyList<Pair<Int, Int>>()
            val bands = listOf(
                y0All to y1All,
                (y0All + (0.24f * spanY).toInt()) to y1All,
                (y0All + (0.24f * spanY).toInt()) to (y1All - (0.16f * spanY).toInt()),
            )
            for ((by0, by1) in bands) {
                val cand = findInBand(by0, by1)
                if (cand.size > best.size) best = cand
            }
            return best
        }

        /**
         * Zero out verified white column gutters inside DBNet's foreground mask BEFORE BFS,
         * while preserving full-width headlines/banners whose ink crosses the gutter.
         */
        fun carveGuttersInFg(
            fg: BooleanArray,
            ink: BooleanArray,
            guttersMap: List<Pair<Int, Int>>,
            mapW: Int,
            mapH: Int,
        ) {
            if (guttersMap.isEmpty()) return
            val rowInk = FloatArray(mapH)
            for ((gx0, gx1) in guttersMap) {
                val gw = max(1, gx1 - gx0)
                for (y in 0 until mapH) {
                    val rowOff = y * mapW
                    var cnt = 0
                    for (x in gx0 until gx1) {
                        if (ink[rowOff + x]) cnt++
                    }
                    rowInk[y] = cnt.toFloat() / gw
                }
                // 11-row box smooth matching Python `np.convolve(row_ink, ones(11)/11, mode="same")`
                for (y in 0 until mapH) {
                    var sum = 0f
                    for (dy in -5..5) {
                        val yy = y + dy
                        if (yy in 0 until mapH) sum += rowInk[yy]
                    }
                    if (sum / 11f <= 0.09f) {
                        val rowOff = y * mapW
                        for (x in gx0 until gx1) fg[rowOff + x] = false
                    }
                }
            }
        }

        /**
         * Partition raw boxes into [Top Banners (-1)] -> [Col 0..K-1] -> [Bottom Footers (100)],
         * merging lines and applying headroom strictly within each column zone.
         */
        fun segmentColumnsAndMergeLines(
            rawBoxes: List<TextBox>,
            origW: Int,
            origH: Int,
            guttersOrig: List<Pair<Int, Int>> = emptyList(),
        ): List<TextBox> {
            if (rawBoxes.isEmpty()) return emptyList()
            if (guttersOrig.isEmpty()) {
                val merged = mergeBoxesIntoLines(rawBoxes)
                return applyMeeteiHeadroom(merged, origW, origH)
            }

            val nCols = guttersOrig.size + 1
            val colBounds = ArrayList<Pair<Int, Int>>(nCols)
            var prevX = 0
            for ((g0, g1) in guttersOrig) {
                val gMid = (g0 + g1) / 2
                colBounds.add(prevX to gMid)
                prevX = gMid
            }
            colBounds.add(prevX to origW)

            val bannerBoxes = ArrayList<TextBox>()
            val colRaw = Array(nCols) { ArrayList<TextBox>() }

            for (b in rawBoxes) {
                val er = (b.height * 0.15f).toInt()
                val bx0Core = b.x0 + er
                val bx1Core = b.x1 - er
                val crosses = guttersOrig.any { (gx0, gx1) -> bx0Core < gx0 && bx1Core > gx1 }
                if (crosses) {
                    bannerBoxes.add(b)
                } else {
                    val cx = 0.5f * (b.x0 + b.x1)
                    var cid = 0
                    for (i in colBounds.indices) {
                        if (cx >= colBounds[i].first && cx <= colBounds[i].second) {
                            cid = i
                            break
                        }
                    }
                    val (c0, c1) = colBounds[cid]
                    val cb = TextBox(max(b.x0, c0), b.y0, min(b.x1, c1), b.y1, columnId = cid)
                    if (cb.width >= 10) colRaw[cid].add(cb)
                }
            }

            val allBodyYs = ArrayList<Float>()
            for (cl in colRaw) for (b in cl) allBodyYs.add(b.yCenter)
            val bodyMidY = if (allBodyYs.isNotEmpty()) medianFloat(allBodyYs) else origH * 0.5f

            val topBanners = bannerBoxes
                .filter { it.yCenter < bodyMidY }
                .map { it.copy(columnId = -1) }
            val botBanners = bannerBoxes
                .filter { it.yCenter >= bodyMidY }
                .map { it.copy(columnId = 100) }

            val mergedCols = ArrayList<List<TextBox>>(nCols)
            for (cid in 0 until nCols) {
                if (colRaw[cid].isNotEmpty()) {
                    val m = mergeBoxesIntoLines(colRaw[cid]).map { it.copy(columnId = cid) }
                    mergedCols.add(applyMeeteiHeadroom(m, origW, origH, colBounds = colBounds[cid]))
                } else {
                    mergedCols.add(emptyList())
                }
            }

            val populatedCols = mergedCols.count { it.size >= 3 }
            if (populatedCols < 2) {
                val merged = mergeBoxesIntoLines(rawBoxes)
                return applyMeeteiHeadroom(merged, origW, origH)
            }

            val result = ArrayList<TextBox>(rawBoxes.size)
            if (topBanners.isNotEmpty()) {
                val m = mergeBoxesIntoLines(topBanners).map { it.copy(columnId = -1) }
                result.addAll(applyMeeteiHeadroom(m, origW, origH))
            }
            for (mc in mergedCols) result.addAll(mc)
            if (botBanners.isNotEmpty()) {
                val m = mergeBoxesIntoLines(botBanners).map { it.copy(columnId = 100) }
                result.addAll(applyMeeteiHeadroom(m, origW, origH))
            }
            return result
        }

        fun fromAssets(
            context: Context,
            env: OrtEnvironment,
            assetPath: String = "models/dbnet_ppocrv4_int8.onnx",
        ): DbNetDetector {
            val modelPath = ModelAssetExtractor.extractOrNull(context, assetPath)
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                runCatching { addXnnpack(mapOf("intra_op_num_threads" to "2")) }
            }
            val session = modelPath?.let { env.createSession(it, opts) }
            return DbNetDetector(env, session)
        }
    }
}
