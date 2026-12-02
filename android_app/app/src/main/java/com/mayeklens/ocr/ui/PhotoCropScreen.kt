package com.mayeklens.ocr.ui

import android.graphics.Bitmap
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CropFree
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Rotate90DegreesCw
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mayeklens.ocr.ml.OcrResult
import com.mayeklens.ocr.ml.TextBox
import kotlin.math.max
import kotlin.math.min

private fun unrotateBoxToZero(box: TextBox, angleDeg: Int, orientedW: Int, orientedH: Int): TextBox {
    val w = max(1, orientedW)
    val h = max(1, orientedH)
    return when (((angleDeg % 360) + 360) % 360) {
        90 -> TextBox(
            x0 = min(box.y0, box.y1),
            y0 = max(0, w - max(box.x0, box.x1)),
            x1 = max(box.y0, box.y1),
            y1 = min(w, w - min(box.x0, box.x1)),
        )
        180 -> TextBox(
            x0 = max(0, w - box.x1),
            y0 = max(0, h - box.y1),
            x1 = min(w, w - box.x0),
            y1 = min(h, h - box.y0),
        )
        270 -> TextBox(
            x0 = max(0, h - max(box.y0, box.y1)),
            y0 = min(box.x0, box.x1),
            x1 = min(h, h - min(box.y0, box.y1)),
            y1 = max(box.x0, box.x1),
        )
        else -> box
    }
}

/**
 * Interactive 4-corner Photo Crop screen launched right after picking an image via the bottom-left
 * `Add photo` button. Includes `Rotate 90°`, `Reset`, `Full Photo`, `Select text`, and sub-pixel
 * aligned detected-line highlight preview.
 */
@Composable
fun PhotoCropScreen(
    bitmap: Bitmap,
    isScanning: Boolean,
    lastResult: OcrResult?,
    showDetectedBoxes: Boolean,
    onRotateBitmap: () -> Unit,
    onRunOcr: (crop: Bitmap) -> Unit,
    onClearResult: () -> Unit,
    onReopenResult: () -> Unit,
    onClose: () -> Unit,
) {
    var selection by remember(bitmap) { mutableStateOf(NormalizedRect.DefaultPhoto) }
    var stageSize by remember { mutableStateOf(IntSize.Zero) }
    val imageBitmap = remember(bitmap) { bitmap.asImageBitmap() }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MayekColors.Obsidian)
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        // Minimal top bar
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
        ) {
            Surface(
                color = MayekColors.FrostedPill,
                shape = CircleShape,
                border = BorderStroke(1.dp, MayekColors.Hairline),
            ) {
                IconButton(onClick = onClose) {
                    Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "Back to camera", tint = MayekColors.OnDark)
                }
            }
            Spacer(Modifier.width(12.dp))
            Text(
                text = "Crop & Select Text",
                color = MayekColors.OnDark,
                fontSize = 17.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.weight(1f),
            )
            if (lastResult != null && lastResult.fullText.isNotBlank() && !isScanning) {
                Surface(
                    onClick = onReopenResult,
                    color = MayekColors.TealDim,
                    shape = RoundedCornerShape(50),
                    border = BorderStroke(1.dp, MayekColors.Teal.copy(alpha = 0.55f)),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                    ) {
                        Icon(Icons.Rounded.Visibility, contentDescription = null, tint = MayekColors.Teal, modifier = Modifier.size(15.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("View result", color = MayekColors.Teal, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }

        // Photo canvas + interactive 4-corner reticle + exact ContentScale.Fit detected box preview
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(horizontal = 8.dp)
                .onSizeChanged { stageSize = it },
        ) {
            Image(
                bitmap = imageBitmap,
                contentDescription = "Selected photo",
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxSize(),
            )

            // Detected text-line highlights mapped strictly into the fitted image crop rectangle
            if (showDetectedBoxes && lastResult != null && lastResult.lines.isNotEmpty()) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val geom = BitmapUtils.computeFittedCropGeometry(
                        photoW = bitmap.width,
                        photoH = bitmap.height,
                        containerW = size.width,
                        containerH = size.height,
                        selection = selection,
                    )
                    val angle = ((lastResult.detectedAngleDeg % 360) + 360) % 360
                    val cropW = if (angle == 90 || angle == 270) lastResult.orientedHeight else lastResult.orientedWidth
                    val cropH = if (angle == 90 || angle == 270) lastResult.orientedWidth else lastResult.orientedHeight
                    val sx = geom.screenWidth / max(1, cropW)
                    val sy = geom.screenHeight / max(1, cropH)
                    for (ln in lastResult.lines) {
                        val b = unrotateBoxToZero(ln.box, angle, lastResult.orientedWidth, lastResult.orientedHeight)
                        val bx = geom.screenLeft + b.x0 * sx
                        val by = geom.screenTop + b.y0 * sy
                        val bw = b.width * sx
                        val bh = b.height * sy
                        drawRoundRect(
                            color = MayekColors.Teal.copy(alpha = 0.20f),
                            topLeft = Offset(bx, by),
                            size = Size(bw, bh),
                            cornerRadius = CornerRadius(6.dp.toPx()),
                        )
                        drawRoundRect(
                            color = MayekColors.Teal.copy(alpha = 0.80f),
                            topLeft = Offset(bx, by),
                            size = Size(bw, bh),
                            cornerRadius = CornerRadius(6.dp.toPx()),
                            style = Stroke(width = 1.4.dp.toPx()),
                        )
                    }
                }
            }

            LensSelectionOverlay(
                selection = selection,
                onSelectionChange = { next ->
                    selection = next
                    if (lastResult != null) onClearResult()
                },
                isScanning = isScanning,
            )
        }

        // Clean Google Lens-style action controls
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 14.dp),
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CropToolPill(
                    icon = Icons.Rounded.Rotate90DegreesCw,
                    label = "Rotate 90°",
                    onClick = onRotateBitmap,
                )
                CropToolPill(
                    icon = Icons.Rounded.Refresh,
                    label = "Reset",
                    onClick = {
                        selection = NormalizedRect.DefaultPhoto
                        if (lastResult != null) onClearResult()
                    },
                )
                CropToolPill(
                    icon = Icons.Rounded.CropFree,
                    label = "Full Photo",
                    onClick = {
                        selection = NormalizedRect.FullPhoto
                        if (lastResult != null) onClearResult()
                    },
                )
            }

            Button(
                onClick = {
                    val crop = BitmapUtils.cropFittedPhoto(
                        photo = bitmap,
                        containerW = stageSize.width.toFloat(),
                        containerH = stageSize.height.toFloat(),
                        selection = selection,
                    )
                    onRunOcr(crop)
                },
                enabled = !isScanning,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MayekColors.Teal,
                    contentColor = Color(0xFF041A15),
                    disabledContainerColor = MayekColors.Teal.copy(alpha = 0.45f),
                ),
                shape = RoundedCornerShape(50),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp),
            ) {
                if (isScanning) {
                    CircularProgressIndicator(
                        color = Color(0xFF041A15),
                        strokeWidth = 2.2.dp,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(10.dp))
                    Text("Reading Meetei Mayek…", fontWeight = FontWeight.SemiBold)
                } else {
                    Icon(Icons.Rounded.TextFields, contentDescription = null, modifier = Modifier.size(19.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Select text", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
                }
            }
        }
    }
}

@Composable
private fun CropToolPill(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    onClick: () -> Unit,
) {
    Surface(
        onClick = onClick,
        color = MayekColors.SurfaceElevated,
        shape = RoundedCornerShape(50),
        border = BorderStroke(1.dp, MayekColors.Hairline),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.padding(horizontal = 13.dp, vertical = 8.dp),
        ) {
            Icon(icon, contentDescription = null, tint = MayekColors.OnDark, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(label, color = MayekColors.OnDark, fontSize = 12.sp, fontWeight = FontWeight.Medium)
        }
    }
}
