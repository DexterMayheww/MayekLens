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
import kotlin.math.max

/**
 * Interactive 4-corner Photo Crop screen launched right after picking an image via the bottom-left
 * `Add photo` button. Includes `Rotate 90°`, `Reset`, `Full Photo`, `Select text`, and visual
 * detected-line highlight preview.
 */
@Composable
fun PhotoCropScreen(
    bitmap: Bitmap,
    isScanning: Boolean,
    lastResult: OcrResult?,
    showDetectedBoxes: Boolean,
    onRotateBitmap: () -> Unit,
    onRunOcr: (crop: Bitmap) -> Unit,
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
            Text("Crop & Select Text", color = MayekColors.OnDark, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
        }

        // Photo canvas + interactive 4-corner reticle + optional detected box preview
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

            // Optional detected text-line highlights on the cropped area (when orientation matched 0°)
            if (showDetectedBoxes && lastResult != null && lastResult.detectedAngleDeg == 0 && lastResult.lines.isNotEmpty()) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val left = selection.left * size.width
                    val top = selection.top * size.height
                    val selW = (selection.right - selection.left) * size.width
                    val selH = (selection.bottom - selection.top) * size.height
                    val sx = selW / max(1, lastResult.orientedWidth)
                    val sy = selH / max(1, lastResult.orientedHeight)
                    for (ln in lastResult.lines) {
                        val bx = left + ln.box.x0 * sx
                        val by = top + ln.box.y0 * sy
                        val bw = ln.box.width * sx
                        val bh = ln.box.height * sy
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
                onSelectionChange = { selection = it },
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
                    onClick = { selection = NormalizedRect.DefaultPhoto },
                )
                CropToolPill(
                    icon = Icons.Rounded.CropFree,
                    label = "Full Photo",
                    onClick = { selection = NormalizedRect.FullPhoto },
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
