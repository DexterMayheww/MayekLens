package com.mayeklens.ocr.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.mayeklens.ocr.ml.DecoderMode
import com.mayeklens.ocr.ml.OcrSettings
import com.mayeklens.ocr.ml.OrientationMode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import org.json.JSONArray
import org.json.JSONObject

private val Context.mayekDataStore by preferencesDataStore(name = "mayeklens_prefs")

data class ScanHistoryItem(
    val id: Long,
    val text: String,
    val confidence: Float,
    val timestampMs: Long,
    val sourceLabel: String,
)

class PreferencesRepository(private val context: Context) {

    private object Keys {
        val ORIENTATION = stringPreferencesKey("orientation_mode")
        val GROUP_SENTENCES = booleanPreferencesKey("group_sentences")
        val FILTER_NOISE = booleanPreferencesKey("filter_noise")
        val DECODER_MODE = stringPreferencesKey("decoder_mode")
        val SHOW_BOXES = booleanPreferencesKey("show_boxes")
        val HISTORY_JSON = stringPreferencesKey("scan_history_json")
    }

    val settingsFlow: Flow<OcrSettings> = context.mayekDataStore.data.map { p ->
        OcrSettings(
            orientationMode = OrientationMode.fromKey(p[Keys.ORIENTATION]),
            groupSentences = p[Keys.GROUP_SENTENCES] ?: true,
            filterNoise = p[Keys.FILTER_NOISE] ?: true,
            decoderMode = DecoderMode.fromKey(p[Keys.DECODER_MODE]),
            showDetectedBoxes = p[Keys.SHOW_BOXES] ?: true,
        )
    }

    val historyFlow: Flow<List<ScanHistoryItem>> = context.mayekDataStore.data.map { p ->
        parseHistory(p[Keys.HISTORY_JSON])
    }

    suspend fun updateSettings(settings: OcrSettings) {
        context.mayekDataStore.edit { p ->
            p[Keys.ORIENTATION] = settings.orientationMode.name
            p[Keys.GROUP_SENTENCES] = settings.groupSentences
            p[Keys.FILTER_NOISE] = settings.filterNoise
            p[Keys.DECODER_MODE] = settings.decoderMode.name
            p[Keys.SHOW_BOXES] = settings.showDetectedBoxes
        }
    }

    suspend fun addHistoryEntry(text: String, confidence: Float, sourceLabel: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        context.mayekDataStore.edit { p ->
            val existing = parseHistory(p[Keys.HISTORY_JSON]).toMutableList()
            val now = System.currentTimeMillis()
            // Avoid consecutive duplicate entries
            if (existing.firstOrNull()?.text == clean) return@edit
            existing.add(0, ScanHistoryItem(now, clean, confidence, now, sourceLabel))
            val trimmed = existing.take(20)
            p[Keys.HISTORY_JSON] = serializeHistory(trimmed)
        }
    }

    suspend fun clearHistory() {
        context.mayekDataStore.edit { p ->
            p.remove(Keys.HISTORY_JSON)
        }
    }

    private fun parseHistory(raw: String?): List<ScanHistoryItem> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            List(arr.length()) { i ->
                val o = arr.getJSONObject(i)
                ScanHistoryItem(
                    id = o.optLong("id", i.toLong()),
                    text = o.optString("text", ""),
                    confidence = o.optDouble("conf", 0.0).toFloat(),
                    timestampMs = o.optLong("ts", 0L),
                    sourceLabel = o.optString("src", "Camera"),
                )
            }
        }.getOrDefault(emptyList())
    }

    private fun serializeHistory(items: List<ScanHistoryItem>): String {
        val arr = JSONArray()
        for (item in items) {
            arr.put(
                JSONObject().apply {
                    put("id", item.id)
                    put("text", item.text)
                    put("conf", item.confidence.toDouble())
                    put("ts", item.timestampMs)
                    put("src", item.sourceLabel)
                }
            )
        }
        return arr.toString()
    }
}
