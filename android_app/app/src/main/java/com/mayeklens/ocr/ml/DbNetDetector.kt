package com.mayeklens.ocr.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin PP-OCRv4 Mobile DBNet ONNX text-line detector (ZERO OpenCV dependency!).
 *
 * Uses fast 4-connected BFS component extraction + unclip padding and applies the proven
 * `padTop = max(7, (lineH * 0.26f).toInt())` headroom so high Meetei Mayek *Nung* (ꯪ)
 * diacritics are never clipped.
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

        // PP-OCRv4 DBNet expects BGR or RGB ImageNet normalized float32 [1, 3, H, W]
        val planeSize = dstW * dstH
        val floatData = FloatArray(3 * planeSize)
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = ((px ushr 16) and 0xFF) / 255f
            val g = ((px ushr 8) and 0xFF) / 255f
            val b = (px and 0xFF) / 255f
            floatData[i] = (r - mean[0]) / std[0]
            floatData[planeSize + i] = (g - mean[1]) / std[1]
            floatData[2 * planeSize + i] = (b - mean[2]) / std[2]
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
        return rawBoxes.sortedWith(compareBy<TextBox> { it.y0 / 24 }.thenBy { it.x0 })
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
        val visited = BooleanArray(mapW * mapH)
        val queue = IntArray(mapW * mapH)
        val boxes = ArrayList<TextBox>()

        val sx = origW.toFloat() / mapW
        val sy = origH.toFloat() / mapH

        for (y in 0 until mapH) {
            val rowOff = y * mapW
            for (x in 0 until mapW) {
                val startIdx = rowOff + x
                if (visited[startIdx] || probMap[startIdx] < probThresh) continue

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
                        if (!visited[nb] && probMap[nb] >= probThresh) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cx + 1 < mapW) {
                        val nb = cur + 1
                        if (!visited[nb] && probMap[nb] >= probThresh) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cy > 0) {
                        val nb = cur - mapW
                        if (!visited[nb] && probMap[nb] >= probThresh) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                    if (cy + 1 < mapH) {
                        val nb = cur + mapW
                        if (!visited[nb] && probMap[nb] >= probThresh) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                }

                if (count < 12) continue
                val meanScore = scoreSum / count
                if (meanScore < boxThresh) continue

                // DBNet shrunk kernel unclip expansion in map coordinates
                val bw = (maxX - minX + 1).toFloat()
                val bh = (maxY - minY + 1).toFloat()
                if (bw < 3f || bh < 3f) continue
                val expand = (bw * bh * 1.55f) / (2f * (bw + bh))

                var ox0 = ((minX - expand * 0.85f) * sx).roundToInt()
                var ox1 = ((maxX + 1 + expand * 0.85f) * sx).roundToInt()
                var oy0 = ((minY - expand * 0.70f) * sy).roundToInt()
                var oy1 = ((maxY + 1 + expand * 0.70f) * sy).roundToInt()

                // Critical Meetei Mayek diacritic headroom: protect high Nung (ꯪ) & bottom Apun (꯭)
                val lineH = max(1, oy1 - oy0)
                val padTop = max(7, (lineH * 0.26f).toInt())
                val padBot = max(4, (lineH * 0.14f).toInt())
                val padSide = max(4, (lineH * 0.16f).toInt())

                ox0 = max(0, ox0 - padSide)
                ox1 = min(origW, ox1 + padSide)
                oy0 = max(0, oy0 - padTop)
                oy1 = min(origH, oy1 + padBot)

                if (ox1 - ox0 >= 10 && oy1 - oy0 >= 10) {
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
