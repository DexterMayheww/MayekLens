package com.mayeklens.ocr.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import kotlin.math.hypot

/** Normalized [0..1] selection rectangle relative to the overlay bounds. */
data class NormalizedRect(
    val left: Float = 0.09f,
    val top: Float = 0.24f,
    val right: Float = 0.91f,
    val bottom: Float = 0.62f,
) {
    val width: Float get() = (right - left).coerceAtLeast(0.08f)
    val height: Float get() = (bottom - top).coerceAtLeast(0.06f)

    companion object {
        val DefaultCamera = NormalizedRect(0.08f, 0.24f, 0.92f, 0.62f)
        val FullFrame = NormalizedRect(0.03f, 0.08f, 0.97f, 0.84f)
        val DefaultPhoto = NormalizedRect(0.06f, 0.12f, 0.94f, 0.88f)
        val FullPhoto = NormalizedRect(0.01f, 0.01f, 0.99f, 0.99f)
    }
}

private enum class DragMode { NONE, TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT, MOVE }

/**
 * Google Lens-style interactive 4-corner selection reticle (`╭ ╮ ╰ ╯`) with dimmed outer scrim,
 * generous corner touch targets, interior repositioning, and subtle scan shimmer.
 */
@Composable
fun LensSelectionOverlay(
    selection: NormalizedRect,
    onSelectionChange: (NormalizedRect) -> Unit,
    isScanning: Boolean,
    modifier: Modifier = Modifier,
    minWidthFrac: Float = 0.18f,
    minHeightFrac: Float = 0.09f,
) {
    val currentSelection by rememberUpdatedState(selection)
    val currentOnChange by rememberUpdatedState(onSelectionChange)
    var dragMode by remember { mutableStateOf(DragMode.NONE) }

    val scanAnim = rememberInfiniteTransition(label = "scan")
    val scanProgress by scanAnim.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1250, easing = LinearEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "scanY",
    )

    Canvas(
        modifier = modifier
            .fillMaxSize()
            .pointerInput(Unit) {
                detectDragGestures(
                    onDragStart = { pos ->
                        val w = size.width.toFloat().coerceAtLeast(1f)
                        val h = size.height.toFloat().coerceAtLeast(1f)
                        val r = currentSelection
                        val lx = r.left * w
                        val rx = r.right * w
                        val ty = r.top * h
                        val by = r.bottom * h
                        val hitRadius = 46.dp.toPx()

                        dragMode = when {
                            hypot(pos.x - lx, pos.y - ty) <= hitRadius -> DragMode.TOP_LEFT
                            hypot(pos.x - rx, pos.y - ty) <= hitRadius -> DragMode.TOP_RIGHT
                            hypot(pos.x - lx, pos.y - by) <= hitRadius -> DragMode.BOTTOM_LEFT
                            hypot(pos.x - rx, pos.y - by) <= hitRadius -> DragMode.BOTTOM_RIGHT
                            pos.x in lx..rx && pos.y in ty..by -> DragMode.MOVE
                            else -> DragMode.NONE
                        }
                    },
                    onDragEnd = { dragMode = DragMode.NONE },
                    onDragCancel = { dragMode = DragMode.NONE },
                    onDrag = { change, dragAmount ->
                        if (dragMode == DragMode.NONE) return@detectDragGestures
                        change.consume()
                        val w = size.width.toFloat().coerceAtLeast(1f)
                        val h = size.height.toFloat().coerceAtLeast(1f)
                        val dx = dragAmount.x / w
                        val dy = dragAmount.y / h
                        val r = currentSelection

                        val next = when (dragMode) {
                            DragMode.TOP_LEFT -> r.copy(
                                left = (r.left + dx).coerceIn(0.01f, r.right - minWidthFrac),
                                top = (r.top + dy).coerceIn(0.01f, r.bottom - minHeightFrac),
                            )
                            DragMode.TOP_RIGHT -> r.copy(
                                right = (r.right + dx).coerceIn(r.left + minWidthFrac, 0.99f),
                                top = (r.top + dy).coerceIn(0.01f, r.bottom - minHeightFrac),
                            )
                            DragMode.BOTTOM_LEFT -> r.copy(
                                left = (r.left + dx).coerceIn(0.01f, r.right - minWidthFrac),
                                bottom = (r.bottom + dy).coerceIn(r.top + minHeightFrac, 0.99f),
                            )
                            DragMode.BOTTOM_RIGHT -> r.copy(
                                right = (r.right + dx).coerceIn(r.left + minWidthFrac, 0.99f),
                                bottom = (r.bottom + dy).coerceIn(r.top + minHeightFrac, 0.99f),
                            )
                            DragMode.MOVE -> {
                                val rw = r.right - r.left
                                val rh = r.bottom - r.top
                                val nl = (r.left + dx).coerceIn(0.01f, 0.99f - rw)
                                val nt = (r.top + dy).coerceIn(0.01f, 0.99f - rh)
                                NormalizedRect(nl, nt, nl + rw, nt + rh)
                            }
                            DragMode.NONE -> r
                        }
                        currentOnChange(next)
                    },
                )
            }
    ) {
        val left = selection.left * size.width
        val top = selection.top * size.height
        val right = selection.right * size.width
        val bottom = selection.bottom * size.height
        val rectW = (right - left).coerceAtLeast(1f)
        val rectH = (bottom - top).coerceAtLeast(1f)
        val cornerR = 20.dp.toPx()

        // 1. Dimmed outer scrim with crisp rounded cutout
        val cutout = Path().apply {
            addRoundRect(
                RoundRect(
                    rect = Rect(left, top, right, bottom),
                    cornerRadius = CornerRadius(cornerR, cornerR),
                )
            )
        }
        clipPath(cutout, clipOp = ClipOp.Difference) {
            drawRect(color = MayekColors.Scrim)
        }

        // 2. Subtle hairline frame
        drawRoundRect(
            color = Color.White.copy(alpha = if (dragMode != DragMode.NONE) 0.45f else 0.22f),
            topLeft = Offset(left, top),
            size = Size(rectW, rectH),
            cornerRadius = CornerRadius(cornerR, cornerR),
            style = Stroke(width = 1.dp.toPx()),
        )

        // 3. Scanning laser shimmer inside selection area while OCR runs
        if (isScanning) {
            val scanY = top + rectH * scanProgress
            drawLine(
                brush = Brush.horizontalGradient(
                    colors = listOf(Color.Transparent, MayekColors.Teal, Color.Transparent),
                    startX = left,
                    endX = right,
                ),
                start = Offset(left + 8.dp.toPx(), scanY),
                end = Offset(right - 8.dp.toPx(), scanY),
                strokeWidth = 2.5.dp.toPx(),
                cap = StrokeCap.Round,
            )
        }

        // 4. Rounded Google Lens 4-corner handles (╭ ╮ ╰ ╯)
        val arm = 24.dp.toPx().coerceAtMost(minOf(rectW, rectH) * 0.35f)
        val stroke = Stroke(width = 3.8.dp.toPx(), cap = StrokeCap.Round)
        val accent = if (dragMode != DragMode.NONE || isScanning) MayekColors.Teal else Color.White

        // Top-Left ╭
        drawPath(
            Path().apply {
                moveTo(left, top + arm + cornerR * 0.4f)
                lineTo(left, top + cornerR)
                quadraticTo(left, top, left + cornerR, top)
                lineTo(left + arm + cornerR * 0.4f, top)
            },
            color = accent,
            style = stroke,
        )
        // Top-Right ╮
        drawPath(
            Path().apply {
                moveTo(right - arm - cornerR * 0.4f, top)
                lineTo(right - cornerR, top)
                quadraticTo(right, top, right, top + cornerR)
                lineTo(right, top + arm + cornerR * 0.4f)
            },
            color = accent,
            style = stroke,
        )
        // Bottom-Left ╰
        drawPath(
            Path().apply {
                moveTo(left, bottom - arm - cornerR * 0.4f)
                lineTo(left, bottom - cornerR)
                quadraticTo(left, bottom, left + cornerR, bottom)
                lineTo(left + arm + cornerR * 0.4f, bottom)
            },
            color = accent,
            style = stroke,
        )
        // Bottom-Right ╯
        drawPath(
            Path().apply {
                moveTo(right - arm - cornerR * 0.4f, bottom)
                lineTo(right - cornerR, bottom)
                quadraticTo(right, bottom, right, bottom - cornerR)
                lineTo(right, bottom - arm - cornerR * 0.4f)
            },
            color = accent,
            style = stroke,
        )
    }
}
