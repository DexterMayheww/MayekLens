package com.mayeklens.ocr.ml

import android.content.Context
import org.json.JSONObject
import kotlin.math.exp

/**
 * Canonical 56-character Meetei Mayek (U+ABC0..U+ABFF) vocabulary, CTC decoder,
 * and orthotactic validator/repairer mirroring `src/mayek_ocr/unicode_grammar.py`.
 */
class MeeteiVocab(
    val idToToken: List<String>,
    val blankId: Int = 0,
    val padId: Int = 1,
    val bosId: Int = 2,
    val eosId: Int = 3,
    val maskId: Int = 4,
    val widthBuckets: IntArray = intArrayOf(128, 256, 384, 512, 768),
    val imgHeight: Int = 64,
) {
    private val specialIds = setOf(blankId, padId, bosId, eosId, maskId)

    data class CtcDecodeResult(
        val text: String,
        val tokenIds: IntArray,
        val tokenConfs: FloatArray,
        val meanConfidence: Float,
    )

    fun decodeTokenIds(ids: IntArray): String {
        val sb = StringBuilder(ids.size)
        for (id in ids) {
            if (id in idToToken.indices && id !in specialIds) {
                sb.append(idToToken[id])
            }
        }
        return sb.toString()
    }

    /** Greedy CTC collapse + per-token peak softmax confidence + orthotactic repair. */
    fun decodeCtcLogits(logits: Array<FloatArray>): CtcDecodeResult {
        val seq = ArrayList<Int>(logits.size)
        val confs = ArrayList<Float>(logits.size)
        var prev = -1

        for (step in logits) {
            var bestId = 0
            var maxVal = step[0]
            for (i in 1 until step.size) {
                if (step[i] > maxVal) {
                    maxVal = step[i]
                    bestId = i
                }
            }
            var sumExp = 0.0
            for (v in step) {
                sumExp += exp((v - maxVal).toDouble())
            }
            val prob = (1.0 / sumExp).toFloat()

            if (bestId != prev && bestId !in specialIds) {
                seq.add(bestId)
                confs.add(prob)
            } else if (bestId == prev && seq.isNotEmpty() && bestId !in specialIds) {
                val last = confs.lastIndex
                if (prob > confs[last]) confs[last] = prob
            }
            prev = bestId
        }

        val rawText = decodeTokenIds(seq.toIntArray())
        val repaired = repairOrthotactics(rawText)
        val meanConf = if (confs.isEmpty()) 0f else confs.sum() / confs.size
        return CtcDecodeResult(
            text = repaired,
            tokenIds = seq.toIntArray(),
            tokenConfs = confs.toFloatArray(),
            meanConfidence = meanConf,
        )
    }

    /**
     * Enforces canonical Meetei Mayek orthotactic rules:
     * - No combining Cheitap / Nung / Lum / Apun at string start or directly after space/punctuation.
     * - At most one vocalic Cheitap (U+ABE3..U+ABEA) per base consonant.
     * - Canonical order: Base -> [Cheitap] -> [Nung U+ABEA] -> [Lum U+ABEC] -> [Apun U+ABED].
     */
    fun repairOrthotactics(input: String): String {
        if (input.isEmpty()) return ""
        val out = StringBuilder(input.length)
        var hasBase = false
        var hasCheitap = false
        var hasNung = false
        var hasLum = false

        for (ch in input) {
            when {
                isMapi(ch) -> {
                    out.append(ch)
                    hasBase = true
                    hasCheitap = false
                    hasNung = false
                    hasLum = false
                }
                isLonsum(ch) -> {
                    out.append(ch)
                    hasBase = false
                    hasCheitap = false
                    hasNung = false
                    hasLum = false
                }
                isVocalicCheitap(ch) -> {
                    if (hasBase && !hasCheitap) {
                        out.append(ch)
                        hasCheitap = true
                    }
                }
                ch == NUNG_CHAR -> {
                    if (hasBase && !hasNung) {
                        out.append(ch)
                        hasNung = true
                    }
                }
                ch == LUM_CHAR -> {
                    if (hasBase && !hasLum) {
                        out.append(ch)
                        hasLum = true
                    }
                }
                ch == APUN_CHAR -> {
                    if (hasBase && out.isNotEmpty() && out.last() != APUN_CHAR) {
                        out.append(ch)
                        hasBase = false
                        hasCheitap = false
                        hasNung = false
                        hasLum = false
                    }
                }
                else -> {
                    out.append(ch)
                    hasBase = false
                    hasCheitap = false
                    hasNung = false
                    hasLum = false
                }
            }
        }
        return out.toString().trim().replace(Regex("\\s+"), " ")
    }

    companion object {
        const val NUNG_CHAR: Char = '\uABEA'
        const val CHEIKHEI_CHAR: Char = '\uABEB'
        const val LUM_CHAR: Char = '\uABEC'
        const val APUN_CHAR: Char = '\uABED'

        fun isMapi(ch: Char): Boolean = ch in '\uABC0'..'\uABDA'
        fun isLonsum(ch: Char): Boolean = ch in '\uABDB'..'\uABE2'
        fun isVocalicCheitap(ch: Char): Boolean = ch in '\uABE3'..'\uABE9'
        fun isMeeteiChar(ch: Char): Boolean = ch in '\uABC0'..'\uABFF'
        fun isMeeteiLetter(ch: Char): Boolean = ch in '\uABC0'..'\uABEF'
        fun isMeeteiDigit(ch: Char): Boolean = ch in '\uABF0'..'\uABF9'

        fun countMeeteiChars(text: String): Int = text.count { isMeeteiChar(it) }
        fun countMeeteiLetters(text: String): Int = text.count { isMeeteiLetter(it) }

        fun fromAssets(context: Context, assetPath: String = "models/vocab_mtei.json"): MeeteiVocab {
            val raw = context.assets.open(assetPath).bufferedReader(Charsets.UTF_8).use { it.readText() }
            val json = JSONObject(raw)
            val arr = json.getJSONArray("id_to_token")
            val tokens = List(arr.length()) { arr.getString(it) }
            val bucketsArr = json.optJSONArray("width_buckets")
            val buckets = if (bucketsArr != null && bucketsArr.length() > 0) {
                IntArray(bucketsArr.length()) { bucketsArr.getInt(it) }
            } else {
                intArrayOf(128, 256, 384, 512, 768)
            }
            return MeeteiVocab(
                idToToken = tokens,
                blankId = json.optInt("blank_id", 0),
                padId = json.optInt("pad_id", 1),
                bosId = json.optInt("bos_id", 2),
                eosId = json.optInt("eos_id", 3),
                maskId = json.optInt("mask_id", 4),
                widthBuckets = buckets,
                imgHeight = json.optInt("img_height", 64),
            )
        }
    }
}
