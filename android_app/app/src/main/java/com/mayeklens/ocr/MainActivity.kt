package com.mayeklens.ocr

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.mayeklens.ocr.data.PreferencesRepository
import com.mayeklens.ocr.ml.OcrEngine
import com.mayeklens.ocr.ml.OcrResult
import com.mayeklens.ocr.ml.OcrSettings
import com.mayeklens.ocr.ui.BitmapUtils
import com.mayeklens.ocr.ui.CameraLensScreen
import com.mayeklens.ocr.ui.HistorySheet
import com.mayeklens.ocr.ui.MayekLensTheme
import com.mayeklens.ocr.ui.OcrResultSheet
import com.mayeklens.ocr.ui.PhotoCropScreen
import com.mayeklens.ocr.ui.SettingsSheet
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    private lateinit var ocrEngine: OcrEngine
    private lateinit var prefsRepo: PreferencesRepository

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        ocrEngine = OcrEngine(applicationContext)
        prefsRepo = PreferencesRepository(applicationContext)

        setContent {
            MayekLensTheme {
                val scope = rememberCoroutineScope()
                val settings by prefsRepo.settingsFlow.collectAsState(initial = OcrSettings())
                val history by prefsRepo.historyFlow.collectAsState(initial = emptyList())

                var hasCameraPerm by remember {
                    mutableStateOf(
                        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                            PackageManager.PERMISSION_GRANTED
                    )
                }
                var isModelWarming by remember { mutableStateOf(true) }
                var isScanning by remember { mutableStateOf(false) }
                var activeResult by remember { mutableStateOf<OcrResult?>(null) }
                var showResultSheet by remember { mutableStateOf(false) }
                var showSettingsSheet by remember { mutableStateOf(false) }
                var showHistorySheet by remember { mutableStateOf(false) }
                var selectedPhoto by remember { mutableStateOf<Bitmap?>(null) }

                val cameraPermLauncher = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestPermission()
                ) { granted ->
                    hasCameraPerm = granted
                }

                val photoPickerLauncher = rememberLauncherForActivityResult(
                    ActivityResultContracts.PickVisualMedia()
                ) { uri ->
                    if (uri == null) return@rememberLauncherForActivityResult
                    scope.launch {
                        val bmp = withContext(Dispatchers.IO) {
                            BitmapUtils.loadBitmapFromUri(this@MainActivity, uri)
                        }
                        if (bmp != null) {
                            selectedPhoto?.recycle()
                            selectedPhoto = bmp
                            activeResult = null
                        } else {
                            Toast.makeText(this@MainActivity, "Could not load photo", Toast.LENGTH_SHORT).show()
                        }
                    }
                }

                // Request camera immediately on first launch & warm up ONNX sessions off the main thread
                LaunchedEffect(Unit) {
                    if (!hasCameraPerm) {
                        cameraPermLauncher.launch(Manifest.permission.CAMERA)
                    }
                    runCatching { ocrEngine.warmup() }
                    isModelWarming = false
                }

                fun runOcrOnCrop(crop: Bitmap, sourceLabel: String) {
                    scope.launch {
                        isScanning = true
                        try {
                            val res = ocrEngine.recognize(crop, settings)
                            activeResult = res
                            showResultSheet = true
                            if (res.fullText.isNotBlank()) {
                                prefsRepo.addHistoryEntry(res.fullText, res.meanConfidence, sourceLabel)
                            }
                        } catch (t: Throwable) {
                            Toast.makeText(
                                this@MainActivity,
                                "OCR error: ${t.message ?: "unknown"}",
                                Toast.LENGTH_LONG,
                            ).show()
                        } finally {
                            crop.recycle()
                            isScanning = false
                        }
                    }
                }

                val currentPhoto = selectedPhoto
                if (currentPhoto != null) {
                    PhotoCropScreen(
                        bitmap = currentPhoto,
                        isScanning = isScanning,
                        lastResult = activeResult,
                        showDetectedBoxes = settings.showDetectedBoxes,
                        onRotateBitmap = {
                            val rotated = BitmapUtils.rotate90Cw(currentPhoto)
                            currentPhoto.recycle()
                            selectedPhoto = rotated
                            activeResult = null
                        },
                        onRunOcr = { crop -> runOcrOnCrop(crop, "Gallery Photo") },
                        onClearResult = { activeResult = null },
                        onReopenResult = { showResultSheet = true },
                        onClose = {
                            currentPhoto.recycle()
                            selectedPhoto = null
                            activeResult = null
                        },
                    )
                } else {
                    CameraLensScreen(
                        hasCameraPermission = hasCameraPerm,
                        isScanning = isScanning,
                        isModelWarming = isModelWarming,
                        hasLastResult = activeResult != null && activeResult!!.fullText.isNotBlank(),
                        onRequestPermission = { cameraPermLauncher.launch(Manifest.permission.CAMERA) },
                        onSelectTextCrop = { crop, label -> runOcrOnCrop(crop, label) },
                        onReopenLastResult = { showResultSheet = true },
                        onPickPhoto = {
                            photoPickerLauncher.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        },
                        onOpenSettings = { showSettingsSheet = true },
                        onOpenHistory = { showHistorySheet = true },
                    )
                }

                if (showResultSheet && activeResult != null) {
                    OcrResultSheet(
                        result = activeResult!!,
                        onDismiss = { showResultSheet = false },
                    )
                }

                if (showSettingsSheet) {
                    SettingsSheet(
                        settings = settings,
                        supportsUltraRefine = ocrEngine.supportsUltraRefine,
                        onUpdate = { updated -> scope.launch { prefsRepo.updateSettings(updated) } },
                        onDismiss = { showSettingsSheet = false },
                    )
                }

                if (showHistorySheet) {
                    HistorySheet(
                        items = history,
                        onClear = { scope.launch { prefsRepo.clearHistory() } },
                        onDismiss = { showHistorySheet = false },
                    )
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        ocrEngine.close()
    }
}
