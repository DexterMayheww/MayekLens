package com.mayeklens.ocr.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.mayeklens.ocr.R

object MayekColors {
    val Obsidian = Color(0xFF080A0F)
    val Surface = Color(0xFF12161F)
    val SurfaceElevated = Color(0xFF1A202D)
    val FrostedPill = Color(0xCC11151E)
    val Hairline = Color(0xFF283042)
    val Teal = Color(0xFF00E5B8)
    val TealDim = Color(0x2E00E5B8)
    val OnDark = Color(0xFFF3F6FB)
    val Muted = Color(0xFF9AA5B8)
    val Scrim = Color(0x9606080D)
    val Danger = Color(0xFFFF6B7A)
}

val MeeteiFontFamily = FontFamily(
    Font(R.font.noto_sans_meetei_mayek_regular, FontWeight.Normal),
    Font(R.font.noto_sans_meetei_mayek_bold, FontWeight.Bold),
)

private val MayekColorScheme = darkColorScheme(
    primary = MayekColors.Teal,
    onPrimary = Color(0xFF041A15),
    secondary = Color(0xFF7AD9FF),
    background = MayekColors.Obsidian,
    surface = MayekColors.Surface,
    surfaceVariant = MayekColors.SurfaceElevated,
    onBackground = MayekColors.OnDark,
    onSurface = MayekColors.OnDark,
    onSurfaceVariant = MayekColors.Muted,
    outline = MayekColors.Hairline,
)

private val MayekTypography = Typography(
    titleLarge = TextStyle(fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    titleMedium = TextStyle(fontSize = 16.sp, fontWeight = FontWeight.SemiBold),
    bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 24.sp),
    bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
    labelLarge = TextStyle(fontSize = 14.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 0.2.sp),
    labelSmall = TextStyle(fontSize = 11.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.4.sp),
)

@Composable
fun MayekLensTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = MayekColorScheme,
        typography = MayekTypography,
        content = content,
    )
}
