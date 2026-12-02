package com.mayeklens.ocr.ml

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class TextBox(
    val x0: Int,
    val y0: Int,
    val x1: Int,
    val y1: Int,
    val columnId: Int = 0,
) {
    val width: Int get() = max(1, x1 - x0)
    val height: Int get() = max(1, y1 - y0)
    val yCenter: Float get() = 0.5f * (y0 + y1)
    val area: Int get() = width * height
}

data class OcrLine(
    val box: TextBox,
    val text: String,
    val confidence: Float,
)

data class SentenceGroup(
    val text: String,
    val boxes: List<TextBox>,
    val paragraphId: Int,
    val confidence: Float,
)

/**
 * Exact Kotlin port of `src/mayek_ocr/postprocess.py`:
 * - Non-Meetei UI/background noise filter (`filterMeeteiNoiseLines`)
 * - Same-row horizontal fragment merging
 * - Spatial paragraph clustering
 * - Meiteilon sentence segmentation on Cheikhei (꯫), danda (।/॥), ?, !, non-decimal .
 */
object MeeteiPostprocessor {

    private val sentenceSplitRe = Regex(
        """(?:[\uABEB\u0964\u0965?!\uFF1F\uFF01]+|(?<!\d)(?<![A-Za-z]\.[A-Za-z])\.(?!\d|\.[A-Za-z]))"""
    )
    private val endsWithTermRe = Regex("""[\uABEB\u0964\u0965?!\uFF1F\uFF01.]\s*$""")
    private const val ASCII_PUNCT = "!@#\$%^&*()-_=+[]{};:'\",.<>/?\\|`~"

    fun filterMeeteiNoiseLines(
        lines: List<OcrLine>,
        enabled: Boolean = true,
    ): List<OcrLine> {
        if (!enabled || lines.size <= 1) return lines

        val kept = ArrayList<OcrLine>(lines.size)
        for (ln in lines) {
            val cleaned = ln.text.trim()
            if (cleaned.isEmpty()) continue
            val nonSpace = cleaned.filter { !it.isWhitespace() }
            if (nonSpace.isEmpty()) continue

            val mLetters = nonSpace.count { MeeteiVocab.isMeeteiLetter(it) }
            val letterRatio = mLetters.toFloat() / nonSpace.length
            val digitPunct = nonSpace.count {
                it.isDigit() || MeeteiVocab.isMeeteiDigit(it) || it in ASCII_PUNCT
            }
            val noiseRatio = digitPunct.toFloat() / nonSpace.length

            val isValid =
                (mLetters >= 2 && letterRatio >= 0.30f && (ln.confidence >= 0.60f || letterRatio >= 0.55f)) ||
                (mLetters >= 1 && ln.confidence >= 0.88f && noiseRatio < 0.55f)
            if (isValid) {
                kept.add(ln.copy(text = cleaned))
            }
        }
        return if (kept.isEmpty()) lines else kept
    }

    private fun unionBoxes(boxes: List<TextBox>, columnId: Int = 0): TextBox = TextBox(
        x0 = boxes.minOf { it.x0 },
        y0 = boxes.minOf { it.y0 },
        x1 = boxes.maxOf { it.x1 },
        y1 = boxes.maxOf { it.y1 },
        columnId = columnId,
    )

    private fun medianFloat(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val s = values.sorted()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else 0.5f * (s[m - 1] + s[m])
    }

    fun mergeSameRowLines(lines: List<OcrLine>): List<OcrLine> {
        val valid = lines.filter { it.text.isNotBlank() }
        if (valid.size <= 1) return valid

        // Preserve column reading order: Top Banners (-1) -> Body Columns (0..K-1) -> Bottom Footers (>=100)
        val byCol = valid.groupBy { it.box.columnId }
        val merged = ArrayList<OcrLine>(valid.size)

        for (colId in byCol.keys.sorted()) {
            val colLines = byCol[colId].orEmpty()
            val ordered = colLines.sortedWith(compareBy<OcrLine> { it.box.yCenter }.thenBy { it.box.x0 })
            val rows = ArrayList<MutableList<OcrLine>>()
            for (ln in ordered) {
                var placed = false
                for (row in rows) {
                    val refY = row.map { it.box.yCenter }.average().toFloat()
                    val refH = medianFloat(row.map { it.box.height.toFloat() })
                    if (abs(ln.box.yCenter - refY) <= 0.48f * min(refH, ln.box.height.toFloat())) {
                        row.add(ln)
                        placed = true
                        break
                    }
                }
                if (!placed) rows.add(mutableListOf(ln))
            }

            val sortedRows = rows.sortedBy { r -> r.map { it.box.yCenter }.average() }
            for (row in sortedRows) {
                row.sortBy { it.box.x0 }
                var cur = row[0]
                for (i in 1 until row.size) {
                    val nxt = row[i]
                    val gapX = nxt.box.x0 - cur.box.x1
                    val refH = min(cur.box.height, nxt.box.height)
                    if (gapX <= 2.6f * refH) {
                        val w1 = max(cur.text.length, 1)
                        val w2 = max(nxt.text.length, 1)
                        val combConf = (cur.confidence * w1 + nxt.confidence * w2) / (w1 + w2)
                        cur = OcrLine(
                            box = unionBoxes(listOf(cur.box, nxt.box), columnId = colId),
                            text = "${cur.text.trim()} ${nxt.text.trim()}",
                            confidence = combConf,
                        )
                    } else {
                        merged.add(cur)
                        cur = nxt
                    }
                }
                merged.add(cur)
            }
        }
        return merged
    }

    private fun horizontalOverlapRatio(a: TextBox, b: TextBox): Float {
        val inter = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
        val denom = max(1, min(a.width, b.width))
        return inter.toFloat() / denom
    }

    fun clusterLinesIntoParagraphs(lines: List<OcrLine>): List<List<OcrLine>> {
        val ordered = mergeSameRowLines(lines)
        if (ordered.size <= 1) return if (ordered.isEmpty()) emptyList() else listOf(ordered)

        val hMed = medianFloat(ordered.map { it.box.height.toFloat() })
        val posGaps = (1 until ordered.size)
            .filter { ordered[it].box.columnId == ordered[it - 1].box.columnId }
            .map { ordered[it].box.y0 - ordered[it - 1].box.y1 }
            .filter { it >= -0.25f * hMed }
            .sorted()

        val typicalGap = if (posGaps.isNotEmpty()) {
            val idx = min(posGaps.lastIndex, max(0, (posGaps.size * 0.35f).toInt()))
            max(0f, posGaps[idx].toFloat())
        } else {
            0.3f * hMed
        }
        val paraGapThresh = max(0.80f * hMed, typicalGap * 1.85f + 0.18f * hMed)

        val paragraphs = mutableListOf(mutableListOf(ordered[0]))
        for (i in 1 until ordered.size) {
            val ln = ordered[i]
            val curPara = paragraphs.last()
            val prev = curPara.last()

            if (ln.box.columnId != prev.box.columnId) {
                val isZoneBanner =
                    prev.box.columnId < 0 || ln.box.columnId < 0 ||
                    prev.box.columnId >= 100 || ln.box.columnId >= 100
                val prevTerminated = endsWithTermRe.containsMatchIn(prev.text)
                if (isZoneBanner || prevTerminated) {
                    paragraphs.add(mutableListOf(ln))
                } else {
                    curPara.add(ln)
                }
                continue
            }

            val gapY = (ln.box.y0 - prev.box.y1).toFloat()
            val hRatio = max(prev.box.height, ln.box.height).toFloat() / max(1, min(prev.box.height, ln.box.height))
            val hOv = horizontalOverlapRatio(prev.box, ln.box)

            val sameColPara = curPara.filter { it.box.columnId == ln.box.columnId }
            val paraX0 = if (sameColPara.isNotEmpty()) sameColPara.minOf { it.box.x0 } else prev.box.x0
            val paraX1 = if (sameColPara.isNotEmpty()) sameColPara.maxOf { it.box.x1 } else prev.box.x1
            val paraW = max(1, paraX1 - paraX0)
            val prevEndedShort = sameColPara.size >= 2 &&
                (prev.box.x1 < paraX1 - 0.32f * paraW) &&
                endsWithTermRe.containsMatchIn(prev.text)

            val isNewPara = gapY > paraGapThresh ||
                hRatio > 1.65f ||
                (hOv < 0.05f && gapY < -0.2f * hMed) ||
                prevEndedShort

            if (isNewPara) paragraphs.add(mutableListOf(ln)) else curPara.add(ln)
        }
        return paragraphs
    }

    private fun splitLineIntoSegments(text: String): List<Pair<String, Boolean>> {
        val cleaned = text.trim().replace(Regex("\\s+"), " ")
        if (cleaned.isEmpty()) return emptyList()

        val segments = ArrayList<Pair<String, Boolean>>()
        var pos = 0
        for (m in sentenceSplitRe.findAll(cleaned)) {
            val end = m.range.last + 1
            val seg = cleaned.substring(pos, end).trim()
            if (seg.isNotEmpty()) segments.add(seg to true)
            pos = end
        }
        val tail = cleaned.substring(pos).trim()
        if (tail.isNotEmpty()) segments.add(tail to false)
        return segments
    }

    fun groupToSentences(lines: List<OcrLine>): List<SentenceGroup> {
        val paraLists = clusterLinesIntoParagraphs(lines)
        val allSentences = ArrayList<SentenceGroup>()

        paraLists.forEachIndexed { pid, paraLines ->
            val bufParts = ArrayList<String>()
            val bufBoxes = ArrayList<TextBox>()
            var confSum = 0f
            var charSum = 0

            fun flush() {
                val joined = bufParts.joinToString(" ").trim().replace(Regex("\\s+"), " ")
                if (joined.isNotEmpty()) {
                    allSentences.add(
                        SentenceGroup(
                            text = joined,
                            boxes = bufBoxes.toList(),
                            paragraphId = pid,
                            confidence = confSum / max(charSum, 1),
                        )
                    )
                }
                bufParts.clear()
                bufBoxes.clear()
                confSum = 0f
                charSum = 0
            }

            for (ln in paraLines) {
                for ((segText, isTerm) in splitLineIntoSegments(ln.text)) {
                    bufParts.add(segText)
                    if (bufBoxes.isEmpty() || bufBoxes.last() != ln.box) {
                        bufBoxes.add(ln.box)
                    }
                    val w = max(segText.length, 1)
                    confSum += ln.confidence * w
                    charSum += w
                    if (isTerm) flush()
                }
            }
            flush()
        }
        return allSentences
    }

    fun formatOutputText(
        lines: List<OcrLine>,
        sentences: List<SentenceGroup>,
        groupSentences: Boolean,
    ): String {
        if (!groupSentences) {
            return mergeSameRowLines(lines).joinToString("\n") { it.text.trim() }.trim()
        }
        if (sentences.isEmpty()) return ""
        val byPara = sentences.groupBy { it.paragraphId }
        return byPara.entries
            .sortedBy { it.key }
            .joinToString("\n\n") { (_, group) ->
                group.joinToString(" ") { it.text.trim() }
            }
            .trim()
    }
}
