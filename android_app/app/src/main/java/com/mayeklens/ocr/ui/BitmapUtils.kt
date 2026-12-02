package com.mayeklens.ocr.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object BitmapUtils {

    /** Load gallery image with EXIF upright rotation and safe max-side downsampling for 6 GB RAM phones. */
    fun loadBitmapFromUri(context: Context, uri: Uri, maxSide: Int = 2048): Bitmap? {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, boundsOpts)
        }
        val rawW = boundsOpts.outWidth
        val rawH = boundsOpts.outHeight
        if (rawW <= 0 || rawH <= 0) return null

        var sample = 1
        while (max(rawW / sample, rawH / sample) > maxSide * 2) {
            sample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: return null

        val exifDeg = context.contentResolver.openInputStream(uri)?.use { stream ->
            when (ExifInterface(stream).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f

        var cur = decoded
        if (exifDeg != 0f) {
            val m = Matrix().apply { postRotate(exifDeg) }
            val rotated = Bitmap.createBitmap(cur, 0, 0, cur.width, cur.height, m, true)
            if (rotated !== cur) cur.recycle()
            cur = rotated
        }

        if (max(cur.width, cur.height) > maxSide) {
            val scale = maxSide.toFloat() / max(cur.width, cur.height)
            val nw = max(1, (cur.width * scale).roundToInt())
            val nh = max(1, (cur.height * scale).roundToInt())
            val scaled = Bitmap.createScaledBitmap(cur, nw, nh, true)
            if (scaled !== cur) cur.recycle()
            cur = scaled
        }
        return cur
    }

    /** Crop a bitmap using normalized [0..1] coordinates (always returns an independent bitmap). */
    fun cropNormalized(source: Bitmap, rect: NormalizedRect): Bitmap {
        val x0 = (rect.left * source.width).roundToInt().coerceIn(0, source.width - 1)
        val y0 = (rect.top * source.height).roundToInt().coerceIn(0, source.height - 1)
        val x1 = (rect.right * source.width).roundToInt().coerceIn(x0 + 1, source.width)
        val y1 = (rect.bottom * source.height).roundToInt().coerceIn(y0 + 1, source.height)
        val cropped = Bitmap.createBitmap(source, x0, y0, max(1, x1 - x0), max(1, y1 - y0))
        return if (cropped === source) source.copy(Bitmap.Config.ARGB_8888, false) else cropped
    }

    /**
     * Crop a PreviewView center-cropped bitmap using the screen-space NormalizedRect.
     * `PreviewView.bitmap` already reflects the exact rendered viewfinder viewport!
     */
    fun cropViewfinderBitmap(previewBitmap: Bitmap, screenRect: NormalizedRect): Bitmap =
        cropNormalized(previewBitmap, screenRect)

    fun rotate90Cw(source: Bitmap): Bitmap {
        val m = Matrix().apply { postRotate(90f) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, m, true)
    }

    /**
     * Exact pixel crop coordinates + corresponding screen-space rectangle inside a `ContentScale.Fit`
     * container. Shared by both `cropFittedPhoto` and `PhotoCropScreen`'s detection box overlay so
     * teal line highlights align with sub-pixel accuracy even when the photo is letterboxed.
     */
    data class FittedCropGeometry(
        val srcX0: Int,
        val srcY0: Int,
        val srcX1: Int,
        val srcY1: Int,
        val screenLeft: Float,
        val screenTop: Float,
        val screenRight: Float,
        val screenBottom: Float,
    ) {
        val screenWidth: Float get() = max(1f, screenRight - screenLeft)
        val screenHeight: Float get() = max(1f, screenBottom - screenTop)
    }

    fun computeFittedCropGeometry(
        photoW: Int,
        photoH: Int,
        containerW: Float,
        containerH: Float,
        selection: NormalizedRect,
    ): FittedCropGeometry {
        val safeW = max(1, photoW)
        val safeH = max(1, photoH)
        if (containerW <= 1f || containerH <= 1f) {
            val x0 = (selection.left * safeW).roundToInt().coerceIn(0, safeW - 1)
            val y0 = (selection.top * safeH).roundToInt().coerceIn(0, safeH - 1)
            val x1 = (selection.right * safeW).roundToInt().coerceIn(x0 + 1, safeW)
            val y1 = (selection.bottom * safeH).roundToInt().coerceIn(y0 + 1, safeH)
            return FittedCropGeometry(x0, y0, x1, y1, 0f, 0f, max(1f, containerW), max(1f, containerH))
        }

        val imgAspect = safeW.toFloat() / safeH
        val boxAspect = containerW / containerH

        val drawW: Float
        val drawH: Float
        val offX: Float
        val offY: Float
        if (imgAspect > boxAspect) {
            drawW = containerW
            drawH = containerW / imgAspect
            offX = 0f
            offY = (containerH - drawH) * 0.5f
        } else {
            drawH = containerH
            drawW = containerH * imgAspect
            offX = (containerW - drawW) * 0.5f
            offY = 0f
        }

        val selL = selection.left * containerW
        val selT = selection.top * containerH
        val selR = selection.right * containerW
        val selB = selection.bottom * containerH

        val relL = ((selL - offX) / drawW).coerceIn(0f, 0.98f)
        val relT = ((selT - offY) / drawH).coerceIn(0f, 0.98f)
        val relR = ((selR - offX) / drawW).coerceIn(min(1f, relL + 0.02f), 1f)
        val relB = ((selB - offY) / drawH).coerceIn(min(1f, relT + 0.02f), 1f)

        val x0 = (relL * safeW).roundToInt().coerceIn(0, safeW - 1)
        val y0 = (relT * safeH).roundToInt().coerceIn(0, safeH - 1)
        val x1 = (relR * safeW).roundToInt().coerceIn(x0 + 1, safeW)
        val y1 = (relB * safeH).roundToInt().coerceIn(y0 + 1, safeH)

        return FittedCropGeometry(
            srcX0 = x0,
            srcY0 = y0,
            srcX1 = x1,
            srcY1 = y1,
            screenLeft = offX + (x0.toFloat() / safeW) * drawW,
            screenTop = offY + (y0.toFloat() / safeH) * drawH,
            screenRight = offX + (x1.toFloat() / safeW) * drawW,
            screenBottom = offY + (y1.toFloat() / safeH) * drawH,
        )
    }

    /**
     * Map normalized overlay rect (over a `ContentScale.Fit` image inside a container)
     * into exact pixel coordinates on the underlying photo bitmap.
     */
    fun cropFittedPhoto(
        photo: Bitmap,
        containerW: Float,
        containerH: Float,
        selection: NormalizedRect,
    ): Bitmap {
        val geom = computeFittedCropGeometry(photo.width, photo.height, containerW, containerH, selection)
        val cropped = Bitmap.createBitmap(
            photo,
            geom.srcX0,
            geom.srcY0,
            max(1, geom.srcX1 - geom.srcX0),
            max(1, geom.srcY1 - geom.srcY0),
        )
        return if (cropped === photo) photo.copy(Bitmap.Config.ARGB_8888, false) else cropped
    }
}
