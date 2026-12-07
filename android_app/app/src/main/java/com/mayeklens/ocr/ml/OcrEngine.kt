package com.mayeklens.ocr.ml

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

enum class DecoderMode(val label: String) {
    FAST_CTC("Fast CTC"),
    ULTRA_REFINE("Ultra Refine");

    companion object {
        fun fromKey(key: String?): DecoderMode =
            entries.firstOrNull { it.name == key } ?: FAST_CTC
    }
}

data class OcrSettings(
    val orientationMode: OrientationMode = OrientationMode.AUTO,
    val groupSentences: Boolean = true,
    val filterNoise: Boolean = true,
    val decoderMode: DecoderMode = DecoderMode.FAST_CTC,
    val showDetectedBoxes: Boolean = true,
)

data class OcrResult(
    val fullText: String,
    val sentences: List<SentenceGroup>,
    val lines: List<OcrLine>,
    val detectedAngleDeg: Int,
    val meanConfidence: Float,
    val latencyMs: Long,
    val decoderUsed: DecoderMode,
    val orientedWidth: Int,
    val orientedHeight: Int,
)

/**
 * Thread-safe offline OCR facade coordinating DBNet detection, 0/90/180/270° orientation,
 * MayekFormer-2D INT8 recognition, and Meiteilon sentence/paragraph postprocessing.
 */
class OcrEngine(private val appContext: Context) {

    private val initMutex = Mutex()
    private val runMutex = Mutex()

    @Volatile
    private var env: OrtEnvironment? = null
    @Volatile
    private var detector: DbNetDetector? = null
    @Volatile
    private var recognizer: MayekFormerRecognizer? = null

    val isReady: Boolean get() = recognizer != null
    val supportsUltraRefine: Boolean get() = recognizer?.supportsUltraRefine == true

    suspend fun warmup() {
        ensureInitialized()
    }

    private suspend fun ensureInitialized() {
        if (recognizer != null) return
        initMutex.withLock {
            if (recognizer != null) return
            withContext(Dispatchers.IO) {
                val ortEnv = OrtEnvironment.getEnvironment()
                val rec = MayekFormerRecognizer.fromAssets(appContext, ortEnv)
                val det = DbNetDetector.fromAssets(appContext, ortEnv)
                env = ortEnv
                recognizer = rec
                detector = det
            }
        }
    }

    suspend fun recognize(bitmap: Bitmap, settings: OcrSettings): OcrResult = withContext(Dispatchers.Default) {
        ensureInitialized()
        val det = requireNotNull(detector)
        val rec = requireNotNull(recognizer)

        runMutex.withLock {
            val startNs = System.nanoTime()
            val oriented = OrientationDetector.detectAndOrient(
                source = bitmap,
                mode = settings.orientationMode,
                detector = det,
                recognizer = rec,
            )

            try {
                val useUltra = settings.decoderMode == DecoderMode.ULTRA_REFINE && rec.supportsUltraRefine
                val rawLines = ArrayList<OcrLine>(oriented.boxes.size)

                // Separate cached predictions from uncached crops so multi-line pages run width-bucketed batching
                val predictionsByIdx = arrayOfNulls<MayekFormerRecognizer.LinePrediction>(oriented.boxes.size)
                val uncachedIndices = ArrayList<Int>(oriented.boxes.size)
                val uncachedCrops = ArrayList<Bitmap>(oriented.boxes.size)

                for (i in oriented.boxes.indices) {
                    val box = oriented.boxes[i]
                    val cached = oriented.cachedPredictions[box]?.takeIf { !useUltra || it.confidence >= 0.90f }
                    if (cached != null) {
                        predictionsByIdx[i] = cached
                    } else {
                        val crop = OrientationDetector.safeCrop(oriented.bitmap, box) ?: continue
                        uncachedIndices.add(i)
                        uncachedCrops.add(crop)
                    }
                }

                try {
                    if (!useUltra && uncachedCrops.size >= 3) {
                        val batched = rec.recognizeLinesBatched(uncachedCrops, batchSize = 4)
                        for (k in batched.indices) {
                            predictionsByIdx[uncachedIndices[k]] = batched[k]
                        }
                    } else {
                        for (k in uncachedCrops.indices) {
                            predictionsByIdx[uncachedIndices[k]] = rec.recognizeLine(uncachedCrops[k], useUltraRefine = useUltra)
                        }
                    }
                } finally {
                    for (crop in uncachedCrops) {
                        if (crop !== oriented.bitmap) crop.recycle()
                    }
                }

                for (i in oriented.boxes.indices) {
                    val pred = predictionsByIdx[i] ?: continue
                    if (pred.text.isNotBlank()) {
                        rawLines.add(OcrLine(oriented.boxes[i], pred.text, pred.confidence))
                    }
                }

                val filtered = MeeteiPostprocessor.filterMeeteiNoiseLines(rawLines, enabled = settings.filterNoise)
                val sentences = MeeteiPostprocessor.groupToSentences(filtered)
                val formatted = MeeteiPostprocessor.formatOutputText(
                    lines = filtered,
                    sentences = sentences,
                    groupSentences = settings.groupSentences,
                )

                val meanConf = if (filtered.isEmpty()) 0f else filtered.map { it.confidence }.average().toFloat()
                val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

                OcrResult(
                    fullText = formatted,
                    sentences = sentences,
                    lines = filtered,
                    detectedAngleDeg = oriented.angleDeg,
                    meanConfidence = meanConf,
                    latencyMs = elapsedMs,
                    decoderUsed = if (useUltra) DecoderMode.ULTRA_REFINE else DecoderMode.FAST_CTC,
                    orientedWidth = oriented.bitmap.width,
                    orientedHeight = oriented.bitmap.height,
                )
            } finally {
                if (oriented.ownsBitmap) oriented.bitmap.recycle()
            }
        }
    }

    fun close() {
        detector?.close()
        recognizer?.close()
    }
}
