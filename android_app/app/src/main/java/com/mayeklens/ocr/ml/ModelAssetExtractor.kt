package com.mayeklens.ocr.ml

import android.content.Context
import android.os.Build
import java.io.File

/**
 * Extracts compressed `.onnx` assets once per app version to internal `filesDir` so:
 * 1. APK stores models DEFLATE-compressed (saving 20-30% APK size).
 * 2. ONNX Runtime loads models directly via native file path (`mmap`), avoiding JVM heap spikes.
 */
object ModelAssetExtractor {

    private fun versionTag(context: Context): String {
        val pkgInfo = runCatching {
            context.packageManager.getPackageInfo(context.packageName, 0)
        }.getOrNull()
        val vc = if (pkgInfo != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) pkgInfo.longVersionCode else @Suppress("DEPRECATION") pkgInfo.versionCode.toLong()
        } else {
            1L
        }
        return "models_v$vc"
    }

    fun extractOrNull(context: Context, assetPath: String): String? {
        val modelName = assetPath.substringAfterLast('/')
        val dirName = versionTag(context)
        val outDir = File(context.filesDir, dirName).apply { mkdirs() }
        val outFile = File(outDir, modelName)

        // Clean stale version directories so updates never leave orphaned models on 64 GB phones
        context.filesDir.listFiles()?.forEach { f ->
            if (f.isDirectory && f.name.startsWith("models_v") && f.name != dirName) {
                runCatching { f.deleteRecursively() }
            }
        }

        if (outFile.exists() && outFile.length() > 0L) {
            return outFile.absolutePath
        }

        return runCatching {
            val tmpFile = File(outDir, "$modelName.tmp")
            context.assets.open(assetPath).use { input ->
                tmpFile.outputStream().use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            if (!tmpFile.renameTo(outFile)) {
                tmpFile.copyTo(outFile, overwrite = true)
                tmpFile.delete()
            }
            outFile.absolutePath
        }.getOrNull()
    }
}
