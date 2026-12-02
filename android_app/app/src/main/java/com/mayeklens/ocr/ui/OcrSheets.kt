package com.mayeklens.ocr.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.RotateRight
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mayeklens.ocr.data.ScanHistoryItem
import com.mayeklens.ocr.ml.DecoderMode
import com.mayeklens.ocr.ml.OcrResult
import com.mayeklens.ocr.ml.OcrSettings
import com.mayeklens.ocr.ml.OrientationMode
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private fun copyToClipboard(context: Context, text: String, label: String = "Meetei Mayek OCR") {
    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
    cm.setPrimaryClip(ClipData.newPlainText(label, text))
    Toast.makeText(context, "Copied Meetei Mayek text", Toast.LENGTH_SHORT).show()
}

private fun shareText(context: Context, text: String) {
    val send = Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"
        putExtra(Intent.EXTRA_TEXT, text)
    }
    context.startActivity(Intent.createChooser(send, "Share Meetei Mayek text"))
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun OcrResultSheet(
    result: OcrResult,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var showPerSentence by remember { mutableStateOf(false) }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = MayekColors.Surface,
        contentColor = MayekColors.OnDark,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 20.dp),
        ) {
            // Metadata strip: Confidence, Detected Rotation, Latency, Decoder
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                MetaPill(
                    text = "${(result.meanConfidence * 100).toInt()}% conf",
                    highlight = result.meanConfidence >= 0.85f,
                )
                if (result.detectedAngleDeg != 0) {
                    MetaPill(text = "↻ ${result.detectedAngleDeg}°", highlight = true)
                }
                MetaPill(text = "${result.latencyMs} ms")
                MetaPill(text = result.decoderUsed.label)
            }

            Spacer(Modifier.height(14.dp))

            if (result.fullText.isBlank()) {
                Surface(
                    color = MayekColors.SurfaceElevated,
                    shape = RoundedCornerShape(18.dp),
                    border = BorderStroke(1.dp, MayekColors.Hairline),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "No Meetei Mayek text detected inside the selection box. Adjust the corners or try better lighting.",
                        color = MayekColors.Muted,
                        fontSize = 14.sp,
                        modifier = Modifier.padding(18.dp),
                    )
                }
            } else {
                // Primary selectable Meetei Mayek text card (generous line-height prevents Nung ꯪ clipping)
                Surface(
                    color = MayekColors.SurfaceElevated,
                    shape = RoundedCornerShape(20.dp),
                    border = BorderStroke(1.dp, MayekColors.Hairline),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 84.dp, max = 280.dp),
                ) {
                    if (!showPerSentence || result.sentences.size <= 1) {
                        SelectionContainer {
                            Text(
                                text = result.fullText,
                                fontFamily = MeeteiFontFamily,
                                fontSize = 21.sp,
                                lineHeight = 36.sp,
                                color = MayekColors.OnDark,
                                modifier = Modifier
                                    .verticalScroll(rememberScrollState())
                                    .padding(horizontal = 18.dp, vertical = 16.dp),
                            )
                        }
                    } else {
                        LazyColumn(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            items(result.sentences) { sg ->
                                Surface(
                                    color = MayekColors.Surface,
                                    shape = RoundedCornerShape(14.dp),
                                    border = BorderStroke(1.dp, MayekColors.Hairline),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable { copyToClipboard(context, sg.text) },
                                ) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                                    ) {
                                        Text(
                                            text = sg.text,
                                            fontFamily = MeeteiFontFamily,
                                            fontSize = 18.sp,
                                            lineHeight = 30.sp,
                                            color = MayekColors.OnDark,
                                            modifier = Modifier.weight(1f),
                                        )
                                        Spacer(Modifier.width(8.dp))
                                        Icon(
                                            imageVector = Icons.Rounded.ContentCopy,
                                            contentDescription = "Copy sentence",
                                            tint = MayekColors.Muted,
                                            modifier = Modifier.size(16.dp),
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))

                // Primary action bar: Copy + Share + optional Sentence cards toggle
                Row(
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Button(
                        onClick = { copyToClipboard(context, result.fullText) },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MayekColors.Teal,
                            contentColor = Color(0xFF041A15),
                        ),
                        shape = RoundedCornerShape(50),
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Rounded.ContentCopy, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Copy all", fontWeight = FontWeight.SemiBold)
                    }

                    OutlinedButton(
                        onClick = { shareText(context, result.fullText) },
                        border = BorderStroke(1.dp, MayekColors.Hairline),
                        shape = RoundedCornerShape(50),
                        modifier = Modifier.weight(0.85f),
                    ) {
                        Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Share", color = MayekColors.OnDark)
                    }
                }

                if (result.sentences.size > 1) {
                    Spacer(Modifier.height(6.dp))
                    TextButton(
                        onClick = { showPerSentence = !showPerSentence },
                        modifier = Modifier.align(Alignment.End),
                    ) {
                        Text(
                            text = if (showPerSentence) "View combined text" else "Tap individual sentences (${result.sentences.size})",
                            color = MayekColors.Teal,
                            fontSize = 13.sp,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MetaPill(text: String, highlight: Boolean = false) {
    Surface(
        color = if (highlight) MayekColors.TealDim else MayekColors.SurfaceElevated,
        shape = RoundedCornerShape(50),
        border = BorderStroke(1.dp, if (highlight) MayekColors.Teal.copy(alpha = 0.45f) else MayekColors.Hairline),
    ) {
        Text(
            text = text,
            color = if (highlight) MayekColors.Teal else MayekColors.Muted,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SettingsSheet(
    settings: OcrSettings,
    supportsUltraRefine: Boolean,
    onUpdate: (OcrSettings) -> Unit,
    onDismiss: () -> Unit,
) {
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        containerColor = MayekColors.Surface,
        contentColor = MayekColors.OnDark,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Text("OCR Settings", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)

            // Orientation override chips
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Rounded.RotateRight, contentDescription = null, tint = MayekColors.Teal, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Orientation", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OrientationMode.entries.forEach { mode ->
                        val selected = settings.orientationMode == mode
                        FilterChip(
                            selected = selected,
                            onClick = { onUpdate(settings.copy(orientationMode = mode)) },
                            label = { Text(mode.label, fontSize = 13.sp) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = MayekColors.TealDim,
                                selectedLabelColor = MayekColors.Teal,
                            ),
                        )
                    }
                }
            }

            // Decoder selector
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Rounded.Speed, contentDescription = null, tint = MayekColors.Teal, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Decoder", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DecoderMode.entries.forEach { dec ->
                        val enabled = dec == DecoderMode.FAST_CTC || supportsUltraRefine
                        val chipLabel = if (dec == DecoderMode.FAST_CTC) "${dec.label} (Recommended)" else dec.label
                        FilterChip(
                            selected = settings.decoderMode == dec,
                            enabled = enabled,
                            onClick = { onUpdate(settings.copy(decoderMode = dec)) },
                            label = { Text(chipLabel, fontSize = 13.sp) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = MayekColors.TealDim,
                                selectedLabelColor = MayekColors.Teal,
                            ),
                        )
                    }
                }
            }

            HorizontalDivider(color = MayekColors.Hairline)

            SettingSwitchRow(
                title = "Group multi-line sentences",
                subtitle = "Split cleanly on Cheikhei (꯫), danda, ?, !, and paragraph gaps",
                checked = settings.groupSentences,
                onCheckedChange = { onUpdate(settings.copy(groupSentences = it)) },
            )
            SettingSwitchRow(
                title = "Filter non-Meetei noise",
                subtitle = "Drop background UI toolbars and random digit artifacts",
                checked = settings.filterNoise,
                onCheckedChange = { onUpdate(settings.copy(filterNoise = it)) },
            )
            SettingSwitchRow(
                title = "Show detected text boxes",
                subtitle = "Highlight recognized line regions on photo / frozen frames",
                checked = settings.showDetectedBoxes,
                onCheckedChange = { onUpdate(settings.copy(showDetectedBoxes = it)) },
            )
        }
    }
}

@Composable
private fun SettingSwitchRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 14.sp, fontWeight = FontWeight.Medium, color = MayekColors.OnDark)
            Text(subtitle, fontSize = 12.sp, color = MayekColors.Muted)
        }
        Spacer(Modifier.width(12.dp))
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color(0xFF041A15),
                checkedTrackColor = MayekColors.Teal,
            ),
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HistorySheet(
    items: List<ScanHistoryItem>,
    onClear: () -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val fmt = remember { SimpleDateFormat("dd MMM, HH:mm", Locale.getDefault()) }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        containerColor = MayekColors.Surface,
        contentColor = MayekColors.OnDark,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 24.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Recent Scans", fontSize = 18.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                if (items.isNotEmpty()) {
                    TextButton(onClick = onClear) {
                        Icon(Icons.Rounded.DeleteOutline, contentDescription = null, tint = MayekColors.Danger, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Clear", color = MayekColors.Danger, fontSize = 13.sp)
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            if (items.isEmpty()) {
                Text(
                    text = "Offline scan history is empty.",
                    color = MayekColors.Muted,
                    fontSize = 14.sp,
                    modifier = Modifier.padding(vertical = 24.dp),
                )
            } else {
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.heightIn(max = 360.dp),
                ) {
                    items(items, key = { it.id }) { item ->
                        Surface(
                            color = MayekColors.SurfaceElevated,
                            shape = RoundedCornerShape(16.dp),
                            border = BorderStroke(1.dp, MayekColors.Hairline),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { copyToClipboard(context, item.text) },
                        ) {
                            Column(modifier = Modifier.padding(14.dp)) {
                                Text(
                                    text = item.text,
                                    fontFamily = MeeteiFontFamily,
                                    fontSize = 17.sp,
                                    lineHeight = 28.sp,
                                    maxLines = 3,
                                    overflow = TextOverflow.Ellipsis,
                                    color = MayekColors.OnDark,
                                )
                                Spacer(Modifier.height(6.dp))
                                Row(
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Text(
                                        text = "${item.sourceLabel} · ${(item.confidence * 100).toInt()}% · ${fmt.format(Date(item.timestampMs))}",
                                        fontSize = 11.sp,
                                        color = MayekColors.Muted,
                                    )
                                    Text("Tap to copy", fontSize = 11.sp, color = MayekColors.Teal)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
