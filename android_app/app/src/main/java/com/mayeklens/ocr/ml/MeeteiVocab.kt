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
     * Exact Kotlin mirror of `src/mayek_ocr/unicode_grammar.py` (`is_valid_next_token` + `repair_orthotactics`):
     * - Canonicalizes reversed mark order `LUM + NUNG` -> `NUNG + LUM`.
     * - Vocalic Cheitap (U+ABE3..U+ABE9) MUST directly follow a Mapi base letter.
     * - Nung (U+ABEA) can follow a Mapi base letter OR a vocalic Cheitap.
     * - Lum Iyek (U+ABEC) can follow Mapi, Lonsum, Vocalic Cheitap, or Nung (never doubled).
     * - Apun Iyek (U+ABED) MUST directly follow a Mapi letter (no chained triple-Apun),
     *   must be followed by a Mapi consonant, and any trailing dangling Apun is stripped.
     */
    fun repairOrthotactics(input: String): String {
        if (input.isEmpty()) return ""
        val normalized = input
            .replace("\u200B", "")
            .replace("\u200C", "")
            .replace("\u200D", "")
            .replace("\uFEFF", "")
            .replace("$LUM_CHAR$NUNG_CHAR", "$NUNG_CHAR$LUM_CHAR")

        val out = StringBuilder(normalized.length)
        for (ch in normalized) {
            if (isValidNextChar(out, ch)) {
                out.append(ch)
            }
        }
        while (out.isNotEmpty() && out[out.length - 1] == APUN_CHAR) {
            out.deleteCharAt(out.length - 1)
        }
        return out.toString().trim().replace(Regex("\\s+"), " ")
    }

    private fun isValidNextChar(prefix: CharSequence, next: Char): Boolean {
        val prev: Char? = if (prefix.isNotEmpty()) prefix[prefix.length - 1] else null

        // 1. Vocalic Cheitap (U+ABE3..U+ABE9) MUST directly follow a Mapi base letter.
        if (isVocalicCheitap(next)) {
            return prev != null && isMapi(prev)
        }

        // 2. Nung (U+ABEA) can follow a Mapi base letter OR a vocalic Cheitap.
        if (next == NUNG_CHAR) {
            return prev != null && (isMapi(prev) || isVocalicCheitap(prev))
        }

        // 3. Lum Iyek (U+ABEC) can follow Mapi, Lonsum, Vocalic Cheitap, or Nung (not doubled).
        if (next == LUM_CHAR) {
            return prev != null && (
                isMapi(prev) || isLonsum(prev) || isVocalicCheitap(prev) || prev == NUNG_CHAR
            )
        }

        // 4. Apun Iyek (U+ABED) MUST follow a Mapi letter (never doubled, no chained C1+꯭+C2+꯭).
        if (next == APUN_CHAR) {
            if (prev == null || !isMapi(prev)) return false
            if (prefix.length >= 2 && prefix[prefix.length - 2] == APUN_CHAR) return false
            return true
        }

        // 5. After Apun Iyek (U+ABED), the next character MUST be a Mapi consonant.
        if (prev == APUN_CHAR) {
            return isMapi(next)
        }

        return true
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
