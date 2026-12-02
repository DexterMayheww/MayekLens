package com.mayeklens.ocr.ui

import android.graphics.Bitmap
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CropFree
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Settings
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
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlin.math.roundToInt

/**
 * Full-screen Google Lens-style live rear-camera viewfinder:
 * - Edge-to-edge CameraX viewfinder with pinch-to-zoom, tap-to-focus, and torch toggle
 * - Expandable/minimizable 4-corner selection area (`╭ ╮ ╰ ╯`)
 * - Floating `Select text` pill anchored right beneath the selection box
 * - Small bottom-left `Add photo` circular gallery button (exact Google Lens ergonomics)
 * - Center freeze-frame shutter so user can freeze shaky text and adjust corners calmly
 */
@Composable
fun CameraLensScreen(
    hasCameraPermission: Boolean,
    isScanning: Boolean,
    isModelWarming: Boolean,
    hasLastResult: Boolean,
    onRequestPermission: () -> Unit,
    onSelectTextCrop: (crop: Bitmap, sourceLabel: String) -> Unit,
    onReopenLastResult: () -> Unit,
    onPickPhoto: () -> Unit,
    onOpenSettings: () -> Unit,
    onOpenHistory: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val density = LocalDensity.current

    var selection by remember { mutableStateOf(NormalizedRect.DefaultCamera) }
    var isFullFrame by remember { mutableStateOf(false) }
    var torchEnabled by remember { mutableStateOf(false) }
    var zoomRatio by remember { mutableFloatStateOf(1f) }
    var frozenBitmap by remember { mutableStateOf<Bitmap?>(null) }

    var cameraRef by remember { mutableStateOf<Camera?>(null) }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            frozenBitmap?.recycle()
            frozenBitmap = null
        }
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(MayekColors.Obsidian),
    ) {
        val screenHpx = with(density) { maxHeight.toPx() }

        if (!hasCameraPermission) {
            // Minimal permission prompt — still lets user pick a gallery photo immediately!
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(32.dp),
            ) {
                Text("MayekLens", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = MayekColors.OnDark)
                Spacer(Modifier.size(10.dp))
                Text(
                    text = "Offline Meetei Mayek OCR needs camera access for the live Lens viewfinder.",
                    color = MayekColors.Muted,
                    fontSize = 14.sp,
                )
                Spacer(Modifier.size(20.dp))
                Button(
                    onClick = onRequestPermission,
                    colors = ButtonDefaults.buttonColors(containerColor = MayekColors.Teal, contentColor = Color(0xFF041A15)),
                    shape = RoundedCornerShape(50),
                ) {
                    Text("Allow Camera", fontWeight = FontWeight.SemiBold)
                }
                Spacer(Modifier.size(12.dp))
                Surface(
                    onClick = onPickPhoto,
                    color = MayekColors.SurfaceElevated,
                    shape = RoundedCornerShape(50),
                    border = BorderStroke(1.dp, MayekColors.Hairline),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp),
                    ) {
                        Icon(Icons.Rounded.PhotoLibrary, contentDescription = null, tint = MayekColors.OnDark, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Add photo from gallery", color = MayekColors.OnDark, fontSize = 14.sp)
                    }
                }
            }
            return@BoxWithConstraints
        }

        // 1. Live full-screen CameraX PreviewView (pinch-to-zoom + tap-to-focus)
        AndroidView(
            factory = { ctx ->
                PreviewView(ctx).apply {
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                    previewViewRef = this

                    val providerFuture = ProcessCameraProvider.getInstance(ctx)
                    providerFuture.addListener({
                        val provider = providerFuture.get()
                        val resSelector = ResolutionSelector.Builder()
                            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                            .setResolutionStrategy(ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY)
                            .build()
                        val preview = Preview.Builder()
                            .setResolutionSelector(resSelector)
                            .build()
                            .also { it.setSurfaceProvider(surfaceProvider) }
                        runCatching {
                            provider.unbindAll()
                            cameraRef = provider.bindToLifecycle(
                                lifecycleOwner,
                                CameraSelector.DEFAULT_BACK_CAMERA,
                                preview,
                            )
                        }
                    }, ContextCompat.getMainExecutor(ctx))
                }
            },
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTransformGestures { _, _, zoom, _ ->
                        val cam = cameraRef ?: return@detectTransformGestures
                        val state = cam.cameraInfo.zoomState.value ?: return@detectTransformGestures
                        val next = (zoomRatio * zoom).coerceIn(state.minZoomRatio, state.maxZoomRatio)
                        zoomRatio = next
                        cam.cameraControl.setZoomRatio(next)
                    }
                }
                .pointerInput(Unit) {
                    detectTapGestures { offset ->
                        val pv = previewViewRef ?: return@detectTapGestures
                        val cam = cameraRef ?: return@detectTapGestures
                        val pt = pv.meteringPointFactory.createPoint(offset.x, offset.y)
                        cam.cameraControl.startFocusAndMetering(FocusMeteringAction.Builder(pt).build())
                    }
                },
        )

        // 2. Frozen frame layer (when user taps shutter to hold text still while adjusting crop handles)
        frozenBitmap?.let { bmp ->
            Image(
                bitmap = remember(bmp) { bmp.asImageBitmap() },
                contentDescription = "Frozen camera frame",
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
        }

        // 3. Interactive 4-corner Google Lens selection reticle
        LensSelectionOverlay(
            selection = selection,
            onSelectionChange = { selection = it },
            isScanning = isScanning,
        )

        // 4. Floating `Select text` pill anchored directly beneath the selection box
        val pillY = (selection.bottom * screenHpx + with(density) { 14.dp.toPx() })
            .coerceIn(with(density) { 120.dp.toPx() }, screenHpx - with(density) { 164.dp.toPx() })
            .roundToInt()

        Box(
            contentAlignment = Alignment.TopCenter,
            modifier = Modifier
                .fillMaxWidth()
                .offset { IntOffset(0, pillY) },
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Surface(
                    onClick = {
                        if (isScanning) return@Surface
                        val src = frozenBitmap ?: previewViewRef?.bitmap ?: return@Surface
                        val crop = BitmapUtils.cropViewfinderBitmap(src, selection)
                        onSelectTextCrop(crop, if (frozenBitmap != null) "Frozen Frame" else "Live Camera")
                    },
                    color = MayekColors.FrostedPill,
                    shape = RoundedCornerShape(50),
                    border = BorderStroke(1.2.dp, MayekColors.Teal.copy(alpha = 0.7f)),
                    shadowElevation = 8.dp,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.padding(horizontal = 20.dp, vertical = 11.dp),
                    ) {
                        if (isScanning) {
                            CircularProgressIndicator(
                                color = MayekColors.Teal,
                                strokeWidth = 2.2.dp,
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(Modifier.width(10.dp))
                            Text("Reading…", color = MayekColors.OnDark, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                        } else {
                            Icon(Icons.Rounded.TextFields, contentDescription = null, tint = MayekColors.Teal, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Select text", color = MayekColors.OnDark, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }

                if (hasLastResult && !isScanning) {
                    Surface(
                        onClick = onReopenLastResult,
                        color = MayekColors.FrostedPill,
                        shape = RoundedCornerShape(50),
                        border = BorderStroke(1.dp, MayekColors.Hairline),
                        shadowElevation = 6.dp,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 11.dp),
                        ) {
                            Icon(Icons.Rounded.Visibility, contentDescription = "View last result", tint = MayekColors.Teal, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Last", color = MayekColors.OnDark, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                        }
                    }
                }
            }
        }

        // 5. Minimal Top Chrome: Torch, Brand Badge, History & Settings
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp)
                .align(Alignment.TopCenter),
        ) {
            ChromeIconButton(
                icon = if (torchEnabled) Icons.Rounded.FlashOn else Icons.Rounded.FlashOff,
                contentDescription = "Toggle flash",
                active = torchEnabled,
                onClick = {
                    torchEnabled = !torchEnabled
                    cameraRef?.cameraControl?.enableTorch(torchEnabled)
                },
            )

            Surface(
                color = MayekColors.FrostedPill,
                shape = RoundedCornerShape(50),
                border = BorderStroke(1.dp, MayekColors.Hairline),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                ) {
                    Text(
                        text = if (frozenBitmap != null) "Frozen · MayekLens" else "MayekLens",
                        color = MayekColors.OnDark,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                    if (isModelWarming) {
                        Spacer(Modifier.width(8.dp))
                        CircularProgressIndicator(
                            color = MayekColors.Teal,
                            strokeWidth = 1.6.dp,
                            modifier = Modifier.size(12.dp),
                        )
                    }
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ChromeIconButton(
                    icon = Icons.Rounded.History,
                    contentDescription = "Recent scans",
                    onClick = onOpenHistory,
                )
                ChromeIconButton(
                    icon = Icons.Rounded.Settings,
                    contentDescription = "OCR Settings",
                    onClick = onOpenSettings,
                )
            }
        }

        // 6. Google Lens Bottom Bar: Small bottom-left `Add photo` gallery button + Center Shutter/Freeze + Expand toggle
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(horizontal = 24.dp, vertical = 22.dp),
        ) {
            // Small bottom-left circular `Add photo` button (exact Google Lens ergonomics!)
            Surface(
                onClick = onPickPhoto,
                color = MayekColors.FrostedPill,
                shape = CircleShape,
                border = BorderStroke(1.2.dp, Color.White.copy(alpha = 0.28f)),
                modifier = Modifier
                    .size(50.dp)
                    .align(Alignment.CenterStart),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = Icons.Rounded.PhotoLibrary,
                        contentDescription = "Add photo",
                        tint = MayekColors.OnDark,
                        modifier = Modifier.size(22.dp),
                    )
                }
            }

            // Center shutter: Freeze live frame (or resume live camera when frozen)
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .size(72.dp)
                    .align(Alignment.Center)
                    .clip(CircleShape)
                    .background(Color.White.copy(alpha = 0.16f))
                    .clickable {
                        if (frozenBitmap != null) {
                            frozenBitmap?.recycle()
                            frozenBitmap = null
                        } else {
                            previewViewRef?.bitmap?.let { shot ->
                                frozenBitmap = shot
                            }
                        }
                    },
            ) {
                Surface(
                    color = if (frozenBitmap != null) MayekColors.Teal else Color.White,
                    shape = CircleShape,
                    modifier = Modifier.size(56.dp),
                ) {
                    if (frozenBitmap != null) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Rounded.PlayArrow,
                                contentDescription = "Resume live camera",
                                tint = Color(0xFF041A15),
                                modifier = Modifier.size(28.dp),
                            )
                        }
                    }
                }
            }

            // Bottom-right quick expand / focus box toggle
            Surface(
                onClick = {
                    isFullFrame = !isFullFrame
                    selection = if (isFullFrame) NormalizedRect.FullFrame else NormalizedRect.DefaultCamera
                },
                color = MayekColors.FrostedPill,
                shape = CircleShape,
                border = BorderStroke(1.2.dp, if (isFullFrame) MayekColors.Teal else Color.White.copy(alpha = 0.28f)),
                modifier = Modifier
                    .size(50.dp)
                    .align(Alignment.CenterEnd),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = Icons.Rounded.CropFree,
                        contentDescription = "Toggle full-frame selection",
                        tint = if (isFullFrame) MayekColors.Teal else MayekColors.OnDark,
                        modifier = Modifier.size(22.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun ChromeIconButton(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    contentDescription: String,
    active: Boolean = false,
    onClick: () -> Unit,
) {
    Surface(
        color = MayekColors.FrostedPill,
        shape = CircleShape,
        border = BorderStroke(1.dp, if (active) MayekColors.Teal else MayekColors.Hairline),
        modifier = Modifier.size(42.dp),
    ) {
        IconButton(onClick = onClick) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = if (active) MayekColors.Teal else MayekColors.OnDark,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}
