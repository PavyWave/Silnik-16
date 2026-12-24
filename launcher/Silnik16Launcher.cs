// MIT License
//
// Copyright (c) 2026 Silnik-16
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.Management;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace Silnik16Launcher
{
    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm());
        }
    }

    internal static class Theme
    {
        public static readonly Color Background = Color.FromArgb(0x0F, 0x17, 0x2A);
        public static readonly Color Card = Color.FromArgb(0x1E, 0x29, 0x3B);
        public static readonly Color CardDeep = Color.FromArgb(0x1E, 0x3A, 0x8A);
        public static readonly Color Accent = Color.FromArgb(0x25, 0x63, 0xEB);
        public static readonly Color AccentBright = Color.FromArgb(0x3B, 0x82, 0xF6);
        public static readonly Color AccentDark = Color.FromArgb(0x1D, 0x4E, 0xD8);
        public static readonly Color Text = Color.FromArgb(0xF8, 0xFA, 0xFC);
        public static readonly Color Muted = Color.FromArgb(0x94, 0xA3, 0xB8);
        public static readonly Color SoftBlue = Color.FromArgb(0x93, 0xC5, 0xFD);
        public static readonly Color Border = Color.FromArgb(0x33, 0x41, 0x55);
        public static readonly Color Input = Color.FromArgb(0x0B, 0x12, 0x20);
        public static readonly Color Success = Color.FromArgb(0x34, 0xD3, 0x99);
        public static readonly Color Warning = Color.FromArgb(0xFB, 0xBF, 0x24);
        public static readonly Color Danger = Color.FromArgb(0xF8, 0x71, 0x71);
        public static readonly Color ExitButton = Color.FromArgb(0xDC, 0x26, 0x26);
        public static readonly Color ExitButtonHover = Color.FromArgb(0xEF, 0x44, 0x44);
        public static readonly Color ExitButtonPress = Color.FromArgb(0xB9, 0x1C, 0x1C);
        public static readonly Color ExitButtonOutline = Color.FromArgb(0x99, 0x1B, 0x1B);
        public static readonly Color Secondary = Color.FromArgb(0x33, 0x41, 0x55);
        public static readonly Color SecondaryHover = Color.FromArgb(0x47, 0x55, 0x69);
        public static readonly Color Footer = Color.FromArgb(0x64, 0x74, 0x8B);

        public static Font MakeFont(float size, FontStyle style)
        {
            return new Font("Segoe UI", size, style, GraphicsUnit.Point);
        }

        public static GraphicsPath RoundedRect(RectangleF rect, float radius)
        {
            GraphicsPath path = new GraphicsPath();
            if (radius <= 0f)
            {
                path.AddRectangle(rect);
                return path;
            }
            float d = radius * 2f;
            if (d > rect.Width) d = rect.Width;
            if (d > rect.Height) d = rect.Height;
            path.AddArc(rect.X, rect.Y, d, d, 180f, 90f);
            path.AddArc(rect.Right - d, rect.Y, d, d, 270f, 90f);
            path.AddArc(rect.Right - d, rect.Bottom - d, d, d, 0f, 90f);
            path.AddArc(rect.X, rect.Bottom - d, d, d, 90f, 90f);
            path.CloseFigure();
            return path;
        }
    }

    internal sealed class ModernButton : Button
    {
        private bool hovered;
        private bool pressed;

        public Color NormalColor { get; set; }
        public Color HoverColor { get; set; }
        public Color PressColor { get; set; }
        public Color OutlineColor { get; set; }
        public int CornerRadius { get; set; }

        public ModernButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            NormalColor = Theme.Accent;
            HoverColor = Theme.AccentBright;
            PressColor = Theme.AccentDark;
            OutlineColor = Color.Empty;
            CornerRadius = 10;
            BackColor = Theme.Background;
            ForeColor = Theme.Text;
            Font = Theme.MakeFont(9.75f, FontStyle.Bold);
            Cursor = Cursors.Hand;
            UseVisualStyleBackColor = false;
            FlatStyle = FlatStyle.Flat;
            FlatAppearance.BorderSize = 0;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(BackColor);

            RectangleF rect = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            Color fill;
            if (!Enabled)
            {
                fill = Theme.Secondary;
            }
            else if (pressed)
            {
                fill = PressColor;
            }
            else if (hovered)
            {
                fill = HoverColor;
            }
            else
            {
                fill = NormalColor;
            }

            using (GraphicsPath path = Theme.RoundedRect(rect, CornerRadius))
            using (SolidBrush brush = new SolidBrush(fill))
            {
                g.FillPath(brush, path);
                if (!OutlineColor.IsEmpty)
                {
                    using (Pen pen = new Pen(OutlineColor, 1.2f))
                    {
                        g.DrawPath(pen, path);
                    }
                }
            }

            Color textColor = Enabled ? ForeColor : Theme.Muted;
            TextFormatFlags flags = TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter |
                TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix;
            Rectangle textRect = new Rectangle(6, 4, Width - 12, Height - 8);
            TextRenderer.DrawText(g, Text, Font, textRect, textColor, flags);
        }

        protected override void OnMouseEnter(EventArgs e)
        {
            hovered = true;
            Invalidate();
            base.OnMouseEnter(e);
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            hovered = false;
            pressed = false;
            Invalidate();
            base.OnMouseLeave(e);
        }

        protected override void OnMouseDown(MouseEventArgs mevent)
        {
            if (mevent.Button == MouseButtons.Left)
            {
                pressed = true;
                Invalidate();
            }
            base.OnMouseDown(mevent);
        }

        protected override void OnMouseUp(MouseEventArgs mevent)
        {
            pressed = false;
            Invalidate();
            base.OnMouseUp(mevent);
        }

        protected override void OnEnabledChanged(EventArgs e)
        {
            Invalidate();
            base.OnEnabledChanged(e);
        }
    }

    internal sealed class CardPanel : Panel
    {
        public CardPanel()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Background;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Theme.Background);

            RectangleF rect = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
            using (GraphicsPath path = Theme.RoundedRect(rect, 14f))
            using (SolidBrush brush = new SolidBrush(Theme.Card))
            using (Pen pen = new Pen(Theme.Border, 1f))
            {
                g.FillPath(brush, path);
                g.DrawPath(pen, path);
            }
            base.OnPaint(e);
        }
    }

    internal sealed class BannerPanel : Panel
    {
        private string subtitle = "";

        public string Subtitle
        {
            get { return subtitle; }
            set
            {
                subtitle = value ?? "";
                Invalidate();
            }
        }

        public BannerPanel()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Background;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
            Rectangle rect = ClientRectangle;
            if (rect.Width <= 0 || rect.Height <= 0) return;

            // Deep blue diagonal gradient
            using (LinearGradientBrush bg = new LinearGradientBrush(rect, Color.FromArgb(0x0B, 0x12, 0x20), Color.FromArgb(0x1D, 0x4E, 0xD8), 15f))
            {
                ColorBlend blend = new ColorBlend(3);
                blend.Colors = new Color[]
                {
                    Color.FromArgb(0x0B, 0x12, 0x20),
                    Color.FromArgb(0x17, 0x2E, 0x6E),
                    Color.FromArgb(0x1D, 0x4E, 0xD8)
                };
                blend.Positions = new float[] { 0f, 0.58f, 1f };
                bg.InterpolationColors = blend;
                g.FillRectangle(bg, rect);
            }

            // Soft radial glow
            using (GraphicsPath glowPath = new GraphicsPath())
            {
                glowPath.AddEllipse(rect.Width - 380, -110, 460, 340);
                using (PathGradientBrush pgb = new PathGradientBrush(glowPath))
                {
                    pgb.CenterColor = Color.FromArgb(92, 0x3B, 0x82, 0xF6);
                    pgb.SurroundColors = new Color[] { Color.FromArgb(0, 0x3B, 0x82, 0xF6) };
                    g.FillPath(pgb, glowPath);
                }
            }

            // Geometric grid (perspective-like verticals + horizontal lines)
            using (Pen gridPen = new Pen(Color.FromArgb(24, 0x93, 0xC5, 0xFD), 1f))
            {
                for (int y = 0; y <= rect.Height; y += 34)
                {
                    g.DrawLine(gridPen, 0, y, rect.Width, y);
                }
                for (int x = -rect.Height; x <= rect.Width + rect.Height; x += 52)
                {
                    g.DrawLine(gridPen, x, 0, x + (int)(rect.Height * 0.42f), rect.Height);
                }
            }

            // Decorative rings on the right
            using (Pen ringPen = new Pen(Color.FromArgb(46, 0x93, 0xC5, 0xFD), 1.2f))
            {
                g.DrawEllipse(ringPen, rect.Width - 190, 28, 230, 230);
                g.DrawEllipse(ringPen, rect.Width - 250, 82, 112, 112);
            }

            // Flowing waves along the bottom
            for (int w = 0; w < 3; w++)
            {
                using (GraphicsPath wave = new GraphicsPath())
                {
                    float baseY = rect.Height - 8f - w * 7f;
                    float amp = 5.5f - w * 1.2f;
                    float phase = w * 1.35f;
                    float len = 0.017f + w * 0.004f;
                    List<PointF> pts = new List<PointF>();
                    for (float x = 0f; x <= rect.Width + 8f; x += 8f)
                    {
                        float y = baseY + (float)Math.Sin(x * len + phase) * amp;
                        pts.Add(new PointF(x, y));
                    }
                    if (pts.Count > 1)
                    {
                        wave.AddLines(pts.ToArray());
                        using (Pen wavePen = new Pen(Color.FromArgb(76 - w * 20, 0x60, 0xA5, 0xFA), 1.5f))
                        {
                            g.DrawPath(wavePen, wave);
                        }
                    }
                }
            }

            // Accent underline
            RectangleF barRect = new RectangleF(38f, 86f, 296f, 4f);
            using (GraphicsPath barPath = Theme.RoundedRect(barRect, 2f))
            using (LinearGradientBrush barBrush = new LinearGradientBrush(barRect, Theme.AccentBright, Color.FromArgb(0x93, 0xC5, 0xFD), 0f))
            {
                g.FillPath(barBrush, barPath);
            }

            // Title and subtitle
            using (Font titleFont = Theme.MakeFont(30f, FontStyle.Bold))
            using (Font subFont = Theme.MakeFont(10f, FontStyle.Regular))
            using (SolidBrush titleBrush = new SolidBrush(Color.White))
            using (SolidBrush subBrush = new SolidBrush(Color.FromArgb(0xBF, 0xDB, 0xFE)))
            {
                g.DrawString("SILNIK-16 // Hybrid Runtime", titleFont, titleBrush, 34f, 20f);
                g.DrawString(subtitle, subFont, subBrush, 38f, 98f);
            }
        }
    }

    internal sealed class SettingSpec
    {
        public string Section;
        public string Key;
        public string Value;

        public SettingSpec(string section, string key, string value)
        {
            Section = section;
            Key = key;
            Value = value;
        }
    }

    internal sealed class Preset
    {
        public string NameRu;
        public string NameEn;
        public SettingSpec[] Settings;
        public SettingSpec[] Options;

        public string GetName(string lang)
        {
            return lang == "en" ? NameEn : NameRu;
        }
    }

    internal sealed class HwInfo
    {
        public string CpuName;
        public int Cores;
        public int Threads;
        public string GpuName;
        public bool Avx2;
        public bool Leve;
    }

    internal sealed class IniFile
    {
        private readonly List<string> lines = new List<string>();
        private string newline = "\r\n";

        public static IniFile Load(string path)
        {
            IniFile file = new IniFile();
            if (!File.Exists(path)) return file;

            string text;
            using (StreamReader reader = new StreamReader(path, Encoding.UTF8, true))
            {
                text = reader.ReadToEnd();
            }
            if (text.Length > 0 && text[0] == '\uFEFF') text = text.Substring(1);

            if (text.IndexOf("\r\n", StringComparison.Ordinal) >= 0)
            {
                file.newline = "\r\n";
            }
            else if (text.IndexOf('\n') >= 0)
            {
                file.newline = "\n";
            }

            string[] raw = text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n');
            int count = raw.Length;
            if (count > 0 && raw[count - 1].Length == 0) count--;
            for (int i = 0; i < count; i++)
            {
                file.lines.Add(raw[i]);
            }
            return file;
        }

        public void SetValue(string section, string key, string value)
        {
            if (section == null) section = "";
            int index = FindKey(section, key);
            if (index < 0)
            {
                index = FindKeyAnywhere(key);
            }
            if (index >= 0)
            {
                string originalKey = ExtractKey(index);
                lines[index] = originalKey + " = " + value;
                return;
            }

            if (section.Length == 0)
            {
                int firstSection = -1;
                for (int i = 0; i < lines.Count; i++)
                {
                    if (IsSectionHeader(lines[i]))
                    {
                        firstSection = i;
                        break;
                    }
                }
                int pos = firstSection >= 0 ? firstSection : lines.Count;
                while (pos > 0 && lines[pos - 1].Trim().Length == 0) pos--;
                lines.Insert(pos, key + " = " + value);
            }
            else
            {
                int header = FindSection(section);
                if (header < 0)
                {
                    if (lines.Count > 0 && lines[lines.Count - 1].Trim().Length != 0) lines.Add("");
                    lines.Add("[" + section + "]");
                    lines.Add(key + " = " + value);
                }
                else
                {
                    int end = lines.Count;
                    for (int i = header + 1; i < lines.Count; i++)
                    {
                        if (IsSectionHeader(lines[i]))
                        {
                            end = i;
                            break;
                        }
                    }
                    int pos = end;
                    while (pos > header + 1 && lines[pos - 1].Trim().Length == 0) pos--;
                    lines.Insert(pos, key + " = " + value);
                }
            }
        }

        public void Save(string path)
        {
            string text = lines.Count == 0 ? "" : string.Join(newline, lines.ToArray()) + newline;
            File.WriteAllText(path, text, new UTF8Encoding(false));
        }

        private int FindKey(string section, string key)
        {
            string current = "";
            for (int i = 0; i < lines.Count; i++)
            {
                if (IsSectionHeader(lines[i]))
                {
                    current = ParseSection(lines[i]);
                    continue;
                }
                string k = ParseKey(lines[i]);
                if (k != null && string.Equals(current, section, StringComparison.OrdinalIgnoreCase) &&
                    string.Equals(k, key, StringComparison.OrdinalIgnoreCase))
                {
                    return i;
                }
            }
            return -1;
        }

        private int FindKeyAnywhere(string key)
        {
            for (int i = 0; i < lines.Count; i++)
            {
                string k = ParseKey(lines[i]);
                if (k != null && string.Equals(k, key, StringComparison.OrdinalIgnoreCase))
                {
                    return i;
                }
            }
            return -1;
        }

        private int FindSection(string section)
        {
            for (int i = 0; i < lines.Count; i++)
            {
                if (IsSectionHeader(lines[i]) &&
                    string.Equals(ParseSection(lines[i]), section, StringComparison.OrdinalIgnoreCase))
                {
                    return i;
                }
            }
            return -1;
        }

        private string ExtractKey(int index)
        {
            string t = lines[index].Trim();
            int eq = t.IndexOf('=');
            return t.Substring(0, eq).Trim();
        }

        private static string ParseKey(string line)
        {
            string t = line.Trim();
            if (t.Length == 0 || t[0] == ';' || t[0] == '#') return null;
            int eq = t.IndexOf('=');
            if (eq <= 0) return null;
            string key = t.Substring(0, eq).Trim();
            return key.Length == 0 ? null : key;
        }

        private static bool IsSectionHeader(string line)
        {
            string t = line.Trim();
            return t.Length >= 2 && t[0] == '[' && t[t.Length - 1] == ']';
        }

        private static string ParseSection(string line)
        {
            string t = line.Trim();
            if (!IsSectionHeader(t)) return "";
            return t.Substring(1, t.Length - 2).Trim();
        }
    }

    internal sealed class MainForm : Form
    {
        private const string AppTitle = "Silnik-16 Launcher v1.0.0";
        private const uint PF_AVX2_INSTRUCTIONS_AVAILABLE = 40;

        [DllImport("kernel32.dll")]
        private static extern bool IsProcessorFeaturePresent(uint processorFeature);

        private readonly string launcherDir;
        private readonly string rootDir;
        private readonly Preset[] presets;

        private BannerPanel banner;
        private Button btnLangRu;
        private Button btnLangEn;

        private Label lblSystemTitle;
        private Label lblCpuVal;
        private Label lblGpuVal;
        private Label lblJitVal;

        private Label lblPresetsTitle;
        private Label lblPresetsHint;
        private Label lblPresetStatus;
        private ModernButton btnPreset4;
        private ModernButton btnPreset6;
        private ModernButton btnPreset8;
        private ModernButton btnPresetPotato;

        private Label lblLaunchTitle;
        private CheckBox chkSeriesS;
        private CheckBox chkLeve;
        private CheckBox chkIntro;
        private Label lblGameDir;
        private TextBox txtGameDir;
        private ModernButton btnBrowse;

        private ModernButton btnMods;
        private ModernButton btnLogs;
        private ModernButton btnSafeExit;
        private ModernButton btnLaunch;
        private Label lblFooter;

        private string lang = "ru";
        private bool hwReady;
        private HwInfo hwInfo;
        private int statusMode; // 0 = idle, 1 = preset applied, 2 = error, 3 = launching, 4 = game exit
        private int statusPreset = -1;
        private bool potatoPresetActive;
        private string statusError = "";
        private string statusExitKey = "";

        private static readonly Dictionary<string, string> Ru = new Dictionary<string, string>
        {
            { "BannerSubtitle", "Лаунчер v1.0.0 · Адаптивные профили графики" },
            { "SystemTitle", "Информация о системе" },
            { "PresetsTitle", "Пресеты графики" },
            { "PresetsHint", "options.ini + settings.ini · UTF-8 без BOM" },
            { "PresetIdle", "Выберите пресет — нужные ключи обновятся в options.ini и settings.ini." },
            { "PresetApplied", "Пресет применён: {0}. Файлы сохранены в UTF-8 без BOM." },
            { "PresetError", "Ошибка записи: {0}" },
            { "Launching", "Запуск Silnik-16…" },
            { "Preset4", "4 ГБ VRAM\nMax FPS" },
            { "Preset6", "6 ГБ VRAM\nBalanced — GTX 1660S" },
            { "Preset8", "8+ ГБ VRAM\nHigh" },
            { "PresetPotato", "Potato / без теней\nMax FPS" },
            { "LaunchTitle", "Параметры запуска" },
            { "ChkSeriesS", "-SeriesS — профиль Series S" },
            { "ChkLeve", "-Leve — лёгкий режим (без Soft-RT)" },
            { "ChkIntro", "-Intro — показывать интро" },
            { "GameDirLabel", "Папка игры:" },
            { "Browse", "Обзор..." },
            { "BrowseDesc", "Выберите папку с дистрибутивом игры" },
            { "ModsBtn", "Открыть папку модов" },
            { "LogsBtn", "Открыть логи" },
            { "ExitBtn", "Безопасный выход из игры" },
            { "ExitSent", "Сигнал закрытия отправлен…" },
            { "ExitNone", "Активный процесс не найден" },
            { "ExitClosed", "Сигнал закрытия отправлен — игра корректно завершилась." },
            { "ExitForced", "Сигнал закрытия отправлен, но процесс не ответил за 4 с — выполнено принудительное завершение." },
            { "ExitError", "Ошибка завершения игры: {0}" },
            { "LaunchBtn", "Запустить Silnik-16" },
            { "Footer", "Silnik-16 v1.0.0\nMIT License" },
            { "Detecting", "Определение..." },
            { "Unknown", "Не удалось определить" },
            { "EnterGameDir", "Укажите папку с дистрибутивом игры." },
            { "ScriptMissing", "Не найден скрипт запуска:\n{0}" },
            { "LaunchFailed", "Не удалось запустить:\n{0}" }
        };

        private static readonly Dictionary<string, string> En = new Dictionary<string, string>
        {
            { "BannerSubtitle", "Launcher v1.0.0 · Adaptive Graphics Profiles" },
            { "SystemTitle", "System Info" },
            { "PresetsTitle", "Graphics Presets" },
            { "PresetsHint", "options.ini + settings.ini · UTF-8 without BOM" },
            { "PresetIdle", "Pick a preset — only the required keys in options.ini and settings.ini are updated." },
            { "PresetApplied", "Preset applied: {0}. Files saved as UTF-8 without BOM." },
            { "PresetError", "Write error: {0}" },
            { "Launching", "Launching Silnik-16…" },
            { "Preset4", "4 GB VRAM\nMax FPS" },
            { "Preset6", "6 GB VRAM\nBalanced — GTX 1660S" },
            { "Preset8", "8+ GB VRAM\nHigh" },
            { "PresetPotato", "Potato / No Shadows\nMax FPS" },
            { "LaunchTitle", "Launch Options" },
            { "ChkSeriesS", "-SeriesS — Series S profile" },
            { "ChkLeve", "-Leve — light mode (no Soft-RT)" },
            { "ChkIntro", "-Intro — show intro" },
            { "GameDirLabel", "Game folder:" },
            { "Browse", "Browse..." },
            { "BrowseDesc", "Select the folder that contains the game distribution" },
            { "ModsBtn", "Open mods folder" },
            { "LogsBtn", "Open logs" },
            { "ExitBtn", "Safe Exit Game" },
            { "ExitSent", "Close signal sent…" },
            { "ExitNone", "No active process found" },
            { "ExitClosed", "Close signal sent — the game exited cleanly." },
            { "ExitForced", "Close signal sent, but the process did not exit within 4 s — it was forcefully terminated." },
            { "ExitError", "Failed to exit the game: {0}" },
            { "LaunchBtn", "Launch Silnik-16" },
            { "Footer", "Silnik-16 v1.0.0\nMIT License" },
            { "Detecting", "Detecting..." },
            { "Unknown", "Unable to detect" },
            { "EnterGameDir", "Please select the game distribution folder." },
            { "ScriptMissing", "Launch script not found:\n{0}" },
            { "LaunchFailed", "Failed to launch:\n{0}" }
        };

        public MainForm()
        {
            this.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            launcherDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            string rootLayoutScript = Path.Combine(Path.Combine(launcherDir, "bin"), "launch-aura.ps1");
            if (File.Exists(rootLayoutScript) && File.Exists(Path.Combine(launcherDir, "options.ini")))
            {
                // Portable root layout: Silnik16.exe sits next to options.ini and bin\launch-aura.ps1.
                rootDir = launcherDir;
            }
            else
            {
                // Legacy layout: Silnik16.exe lives in the launcher\ subfolder; use its parent.
                DirectoryInfo parent = Directory.GetParent(launcherDir);
                rootDir = parent != null ? parent.FullName : launcherDir;
            }
            presets = BuildPresets();

            BuildUi();
            LoadGameDir();
            ApplyLanguage();
            StartHardwareDetection();
        }

        private static SettingSpec S(string section, string key, string value)
        {
            return new SettingSpec(section, key, value);
        }

        private static Preset[] BuildPresets()
        {
            Preset p4 = new Preset();
            p4.NameRu = "4 ГБ VRAM (Max FPS)";
            p4.NameEn = "4 GB VRAM (Max FPS)";
            p4.Settings = new SettingSpec[]
            {
                S("", "resolution", "1280x720"),
                S("", "upscaler", "fsr"),
                S("", "upscaler_mode", "ultra performance"),
                S("", "frame_generation", "2x"),
                S("", "upscaler_sharpener", "rcas"),
                S("", "frame_generator", "fsr"),
                S("picture", "texture_detail", "2 levels down"),
                S("picture", "draw_scale", "20%"),
                S("untested", "grass_lod", "0.25"),
                S("untested", "small_cull_threshold", "4"),
                S("untested", "shadow_grass_shadows", "low"),
                S("", "taa", "1"),
                S("untested", "ssro_sample_count", "1")
            };
            p4.Options = new SettingSpec[]
            {
                S("", "frame_rate", "30"),
                S("", "stream_budget", "low"),
                S("", "voxel_grid", "low")
            };

            Preset p6 = new Preset();
            p6.NameRu = "6 ГБ VRAM (Balanced — GTX 1660S)";
            p6.NameEn = "6 GB VRAM (Balanced — GTX 1660S)";
            p6.Settings = new SettingSpec[]
            {
                S("", "resolution", "1280x720"),
                S("", "upscaler", "fsr"),
                S("", "upscaler_mode", "performance"),
                S("", "frame_generation", "2x"),
                S("", "frame_generator", "fsr"),
                S("picture", "draw_scale", "50%"),
                S("untested", "grass_lod", "0.25"),
                S("untested", "small_cull_threshold", "4"),
                S("picture", "texture_detail", "2 levels down"),
                S("", "taa", "1"),
                S("untested", "ssro_sample_count", "1")
            };
            p6.Options = new SettingSpec[]
            {
                S("", "stream_budget", "low"),
                S("", "voxel_grid", "low")
            };

            Preset p8 = new Preset();
            p8.NameRu = "8+ ГБ VRAM (High)";
            p8.NameEn = "8+ GB VRAM (High)";
            p8.Settings = new SettingSpec[]
            {
                S("", "resolution", "1920x1080"),
                S("", "upscaler", "fsr"),
                S("", "upscaler_mode", "quality"),
                S("", "frame_generation", "2x"),
                S("", "frame_generator", "fsr"),
                S("picture", "draw_scale", "100%"),
                S("untested", "grass_lod", "1"),
                S("untested", "small_cull_threshold", "1"),
                S("picture", "texture_detail", "full"),
                S("", "taa", "1"),
                S("untested", "ssro_sample_count", "1")
            };
            p8.Options = new SettingSpec[]
            {
                S("", "stream_budget", "medium"),
                S("", "voxel_grid", "low")
            };

            Preset potato = new Preset();
            potato.NameRu = "Potato / без теней (Max FPS)";
            potato.NameEn = "Potato / No Shadows (Max FPS)";
            potato.Settings = new SettingSpec[]
            {
                S("", "resolution", "1280x720"),
                S("", "upscaler", "fsr"),
                S("", "upscaler_mode", "ultra performance"),
                S("", "upscaler_sharpening", "off"),
                S("", "upscaler_sharpener", "rcas"),
                S("", "ray_reconstruction", "off"),
                S("", "frame_generation", "off"),
                S("", "frame_warp", "off"),
                S("", "taa", "1"),
                S("picture", "texture_detail", "2 levels down"),
                S("picture", "depth_of_field", "off"),
                S("picture", "vignette", "off"),
                S("picture", "aim_vignette", "off"),
                S("picture", "dark_edges", "off"),
                S("picture", "heat_haze", "off"),
                S("picture", "draw_scale", "20%"),
                S("picture", "crowd_density", "0%"),
                S("picture", "traffic_density", "0%"),
                S("picture", "motion_blur", "off"),
                S("untested", "directional_shadow_quality", "low"),
                S("untested", "local_shadow_quality", "low"),
                S("untested", "shadow_soft_shadows", "low"),
                S("untested", "shadow_grass_shadows", "low"),
                S("untested", "shadow_alpha_shadow_quality", "low"),
                S("untested", "shadow_alpha_tinted_shadows", "off"),
                S("untested", "shadow_long_shadows", "off"),
                S("untested", "shadow_particle_shadows", "off"),
                S("untested", "rt_directional_shadows", "low"),
                S("untested", "rt_local_shadows", "low"),
                S("untested", "rt_lod_light_shadows", "off"),
                S("untested", "rt_dynamic_shadows", "off"),
                S("untested", "world_height_shadow_quality", "0"),
                S("untested", "directional_screen_space_shadow_quality", "0"),
                S("untested", "reflection_quality", "low"),
                S("untested", "mirror_quality", "low"),
                S("untested", "global_illumination_quality", "low"),
                S("untested", "lighting_quality", "low"),
                S("untested", "bvh_quality", "low"),
                S("untested", "water_reflection_ssr", "off"),
                S("untested", "water_reflection_res_x", "256"),
                S("untested", "water_reflection_res_y", "128"),
                S("untested", "ssro_sample_count", "1"),
                S("untested", "particle_quality", "low"),
                S("untested", "lod_scale", "0.25"),
                S("untested", "grass_lod", "0.25"),
                S("untested", "small_cull_threshold", "4"),
                S("untested", "tex_lod_scale_global", "0.25"),
                S("untested", "decal_quality", "low"),
                S("untested", "decoration_resolution_shift", "3"),
                S("untested", "texture_streaming_quality", "low"),
                S("untested", "max_tex_upgrades_per_frame", "1"),
                S("untested", "pom_quality", "low"),
                S("untested", "tessellation", "low"),
                S("untested", "tree_quality", "low"),
                S("untested", "tree_tessellation_enabled", "off"),
                S("untested", "imposter_quality", "low"),
                S("untested", "vehicle_lod_bias", "-1"),
                S("untested", "vehicle_hd_count", "0"),
                S("untested", "vehicle_max_texture_quality", "low"),
                S("untested", "ped_max_texture_quality", "low"),
                S("untested", "ped_prop_max_texture_quality", "low"),
                S("untested", "weapon_max_texture_quality", "low"),
                S("untested", "hair_gpu_memory_budget", "low"),
                S("untested", "hair_simulation_quality", "low"),
                S("untested", "fur_display_quality", "low"),
                S("untested", "subsurface_scatter_quality", "low"),
                S("untested", "alpha_transmission", "low"),
                S("untested", "deepsurface_quality", "low"),
                S("untested", "damage_models_enabled", "off"),
                S("untested", "map_msaa", "off"),
                S("untested", "volumetrics_quality", "low"),
                S("untested", "volumetrics_lighting_quality", "low"),
                S("untested", "volumetrics_raymarch_resolution_unclamped", "off"),
                S("untested", "water_quality", "low"),
                S("untested", "water_lighting_quality", "low"),
                S("untested", "water_simulation_quality", "low"),
                S("untested", "water_surface_wave_sim_quality", "low"),
                S("untested", "water_tessellation_quality", "low"),
                S("untested", "timecycle_quality", "low")
            };
            potato.Options = new SettingSpec[]
            {
                S("", "frame_rate", "60"),
                S("", "stream_budget", "low"),
                S("", "voxel_grid", "off")
            };

            return new Preset[] { p4, p6, p8, potato };
        }

        private string T(string key)
        {
            Dictionary<string, string> dict = lang == "en" ? En : Ru;
            string value;
            return dict.TryGetValue(key, out value) ? value : key;
        }

        private void BuildUi()
        {
            SuspendLayout();

            Text = AppTitle;
            ClientSize = new Size(980, 732);
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Theme.Background;
            ForeColor = Theme.Text;
            Font = Theme.MakeFont(9.5f, FontStyle.Regular);
            AutoScaleMode = AutoScaleMode.None;
            DoubleBuffered = true;

            // ---------- Banner ----------
            banner = new BannerPanel();
            banner.Dock = DockStyle.Top;
            banner.Height = 154;
            Controls.Add(banner);

            btnLangRu = MakeLangButton("RU");
            btnLangEn = MakeLangButton("EN");
            btnLangRu.Click += delegate { SetLanguage("ru"); };
            btnLangEn.Click += delegate { SetLanguage("en"); };
            banner.Controls.Add(btnLangRu);
            banner.Controls.Add(btnLangEn);
            banner.Resize += delegate
            {
                btnLangEn.Location = new Point(banner.ClientSize.Width - 22 - btnLangEn.Width, 22);
                btnLangRu.Location = new Point(btnLangEn.Left - 6 - btnLangRu.Width, 22);
            };
            btnLangEn.Location = new Point(banner.ClientSize.Width - 22 - btnLangEn.Width, 22);
            btnLangRu.Location = new Point(btnLangEn.Left - 6 - btnLangRu.Width, 22);

            // ---------- System Info card ----------
            CardPanel cardSystem = new CardPanel();
            cardSystem.Location = new Point(20, 170);
            cardSystem.Size = new Size(940, 150);
            Controls.Add(cardSystem);

            cardSystem.Controls.Add(MakeAccentBar(22, 16));
            lblSystemTitle = MakeCardTitle("", 34, 13);
            cardSystem.Controls.Add(lblSystemTitle);

            cardSystem.Controls.Add(MakeTag("CPU", 24, 52));
            cardSystem.Controls.Add(MakeTag("GPU", 24, 82));
            cardSystem.Controls.Add(MakeTag("JIT", 24, 112));

            lblCpuVal = MakeValueLabel(92, 52);
            lblGpuVal = MakeValueLabel(92, 82);
            lblJitVal = MakeValueLabel(92, 112);
            lblJitVal.Font = Theme.MakeFont(9.5f, FontStyle.Bold);
            cardSystem.Controls.Add(lblCpuVal);
            cardSystem.Controls.Add(lblGpuVal);
            cardSystem.Controls.Add(lblJitVal);

            // ---------- Presets card ----------
            CardPanel cardPresets = new CardPanel();
            cardPresets.Location = new Point(20, 334);
            cardPresets.Size = new Size(940, 156);
            Controls.Add(cardPresets);

            cardPresets.Controls.Add(MakeAccentBar(22, 16));
            lblPresetsTitle = MakeCardTitle("", 34, 13);
            cardPresets.Controls.Add(lblPresetsTitle);

            lblPresetsHint = new Label();
            lblPresetsHint.Location = new Point(420, 17);
            lblPresetsHint.Size = new Size(498, 20);
            lblPresetsHint.AutoSize = false;
            lblPresetsHint.TextAlign = ContentAlignment.MiddleRight;
            lblPresetsHint.Font = Theme.MakeFont(8.5f, FontStyle.Regular);
            lblPresetsHint.ForeColor = Theme.Muted;
            lblPresetsHint.BackColor = Theme.Card;
            cardPresets.Controls.Add(lblPresetsHint);

            btnPreset4 = MakePresetButton(22, 215);
            btnPreset6 = MakePresetButton(249, 215);
            btnPreset8 = MakePresetButton(476, 215);
            btnPresetPotato = MakePresetButton(703, 215);
            btnPreset4.Click += delegate { ApplyPreset(0); };
            btnPreset6.Click += delegate { ApplyPreset(1); };
            btnPreset8.Click += delegate { ApplyPreset(2); };
            btnPresetPotato.Click += delegate { ApplyPreset(3); };
            cardPresets.Controls.Add(btnPreset4);
            cardPresets.Controls.Add(btnPreset6);
            cardPresets.Controls.Add(btnPreset8);
            cardPresets.Controls.Add(btnPresetPotato);

            lblPresetStatus = new Label();
            lblPresetStatus.Location = new Point(24, 124);
            lblPresetStatus.Size = new Size(892, 20);
            lblPresetStatus.AutoSize = false;
            lblPresetStatus.AutoEllipsis = true;
            lblPresetStatus.Font = Theme.MakeFont(8.75f, FontStyle.Regular);
            lblPresetStatus.ForeColor = Theme.Muted;
            lblPresetStatus.BackColor = Theme.Card;
            lblPresetStatus.TextAlign = ContentAlignment.MiddleLeft;
            cardPresets.Controls.Add(lblPresetStatus);

            // ---------- Launch card ----------
            CardPanel cardLaunch = new CardPanel();
            cardLaunch.Location = new Point(20, 504);
            cardLaunch.Size = new Size(940, 132);
            Controls.Add(cardLaunch);

            cardLaunch.Controls.Add(MakeAccentBar(22, 16));
            lblLaunchTitle = MakeCardTitle("", 34, 13);
            cardLaunch.Controls.Add(lblLaunchTitle);

            chkSeriesS = MakeCheckBox(24, 49);
            chkLeve = MakeCheckBox(326, 49);
            chkIntro = MakeCheckBox(636, 49);
            chkSeriesS.Checked = true;
            chkLeve.Checked = false;
            chkIntro.Checked = false;
            cardLaunch.Controls.Add(chkSeriesS);
            cardLaunch.Controls.Add(chkLeve);
            cardLaunch.Controls.Add(chkIntro);

            lblGameDir = new Label();
            lblGameDir.Location = new Point(24, 94);
            lblGameDir.AutoSize = true;
            lblGameDir.Font = Theme.MakeFont(9.5f, FontStyle.Regular);
            lblGameDir.ForeColor = Theme.Text;
            lblGameDir.BackColor = Theme.Card;
            cardLaunch.Controls.Add(lblGameDir);

            txtGameDir = new TextBox();
            txtGameDir.Location = new Point(146, 90);
            txtGameDir.Width = 660;
            txtGameDir.Font = Theme.MakeFont(10f, FontStyle.Regular);
            txtGameDir.BackColor = Theme.Input;
            txtGameDir.ForeColor = Theme.Text;
            txtGameDir.BorderStyle = BorderStyle.FixedSingle;
            txtGameDir.Leave += delegate { SaveGameDir(false); };
            txtGameDir.KeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.KeyCode == Keys.Enter)
                {
                    e.SuppressKeyPress = true;
                    e.Handled = true;
                    SaveGameDir(false);
                }
            };
            cardLaunch.Controls.Add(txtGameDir);

            btnBrowse = new ModernButton();
            btnBrowse.Location = new Point(820, 86);
            btnBrowse.Size = new Size(100, 34);
            btnBrowse.BackColor = Theme.Card;
            btnBrowse.NormalColor = Theme.Secondary;
            btnBrowse.HoverColor = Theme.SecondaryHover;
            btnBrowse.PressColor = Theme.CardDeep;
            btnBrowse.OutlineColor = Theme.SecondaryHover;
            btnBrowse.CornerRadius = 8;
            btnBrowse.Font = Theme.MakeFont(9.25f, FontStyle.Bold);
            btnBrowse.Click += delegate { BrowseGameDir(); };
            cardLaunch.Controls.Add(btnBrowse);

            // ---------- Bottom bar ----------
            btnMods = new ModernButton();
            btnMods.Location = new Point(20, 654);
            btnMods.Size = new Size(166, 54);
            btnMods.BackColor = Theme.Background;
            btnMods.NormalColor = Theme.Card;
            btnMods.HoverColor = Theme.Secondary;
            btnMods.PressColor = Color.FromArgb(0x0B, 0x12, 0x20);
            btnMods.OutlineColor = Theme.Border;
            btnMods.CornerRadius = 12;
            btnMods.Click += delegate { OpenFolder(Path.Combine(rootDir, "mods")); };
            Controls.Add(btnMods);

            btnLogs = new ModernButton();
            btnLogs.Location = new Point(200, 654);
            btnLogs.Size = new Size(126, 54);
            btnLogs.BackColor = Theme.Background;
            btnLogs.NormalColor = Theme.Card;
            btnLogs.HoverColor = Theme.Secondary;
            btnLogs.PressColor = Color.FromArgb(0x0B, 0x12, 0x20);
            btnLogs.OutlineColor = Theme.Border;
            btnLogs.CornerRadius = 12;
            btnLogs.Click += delegate { OpenFolder(Path.Combine(rootDir, "logs")); };
            Controls.Add(btnLogs);

            btnSafeExit = new ModernButton();
            btnSafeExit.Location = new Point(340, 654);
            btnSafeExit.Size = new Size(230, 54);
            btnSafeExit.BackColor = Theme.Background;
            btnSafeExit.NormalColor = Theme.ExitButton;
            btnSafeExit.HoverColor = Theme.ExitButtonHover;
            btnSafeExit.PressColor = Theme.ExitButtonPress;
            btnSafeExit.OutlineColor = Theme.ExitButtonOutline;
            btnSafeExit.CornerRadius = 12;
            btnSafeExit.Font = Theme.MakeFont(9.5f, FontStyle.Bold);
            btnSafeExit.Click += delegate { SafeExitGame(); };
            Controls.Add(btnSafeExit);

            lblFooter = new Label();
            lblFooter.Location = new Point(584, 654);
            lblFooter.Size = new Size(126, 54);
            lblFooter.AutoSize = false;
            lblFooter.TextAlign = ContentAlignment.MiddleCenter;
            lblFooter.Font = Theme.MakeFont(8.5f, FontStyle.Regular);
            lblFooter.ForeColor = Theme.Footer;
            lblFooter.BackColor = Theme.Background;
            Controls.Add(lblFooter);

            btnLaunch = new ModernButton();
            btnLaunch.Location = new Point(724, 654);
            btnLaunch.Size = new Size(236, 54);
            btnLaunch.BackColor = Theme.Background;
            btnLaunch.NormalColor = Theme.Accent;
            btnLaunch.HoverColor = Theme.AccentBright;
            btnLaunch.PressColor = Theme.AccentDark;
            btnLaunch.CornerRadius = 12;
            btnLaunch.Font = Theme.MakeFont(11.5f, FontStyle.Bold);
            btnLaunch.Click += delegate { LaunchGame(); };
            Controls.Add(btnLaunch);

            ResumeLayout(true);
        }

        private static Button MakeLangButton(string text)
        {
            Button button = new Button();
            button.Text = text;
            button.Size = new Size(46, 28);
            button.Font = Theme.MakeFont(9f, FontStyle.Bold);
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderSize = 0;
            button.FlatAppearance.MouseOverBackColor = Theme.Accent;
            button.FlatAppearance.MouseDownBackColor = Theme.AccentDark;
            button.BackColor = Theme.Card;
            button.ForeColor = Theme.SoftBlue;
            button.Cursor = Cursors.Hand;
            button.UseVisualStyleBackColor = false;
            button.TabStop = false;
            return button;
        }

        private static Panel MakeAccentBar(int x, int y)
        {
            Panel bar = new Panel();
            bar.Location = new Point(x, y);
            bar.Size = new Size(4, 18);
            bar.BackColor = Theme.AccentBright;
            return bar;
        }

        private static Label MakeCardTitle(string text, int x, int y)
        {
            Label label = new Label();
            label.Text = text;
            label.Location = new Point(x, y);
            label.AutoSize = true;
            label.Font = Theme.MakeFont(11.5f, FontStyle.Bold);
            label.ForeColor = Theme.Text;
            label.BackColor = Theme.Card;
            return label;
        }

        private static Label MakeTag(string text, int x, int y)
        {
            Label label = new Label();
            label.Text = text;
            label.Location = new Point(x, y);
            label.AutoSize = true;
            label.Font = Theme.MakeFont(9f, FontStyle.Bold);
            label.ForeColor = Theme.AccentBright;
            label.BackColor = Theme.Card;
            return label;
        }

        private static Label MakeValueLabel(int x, int y)
        {
            Label label = new Label();
            label.Location = new Point(x, y);
            label.Size = new Size(824, 22);
            label.AutoSize = false;
            label.AutoEllipsis = true;
            label.TextAlign = ContentAlignment.MiddleLeft;
            label.Font = Theme.MakeFont(9.5f, FontStyle.Regular);
            label.ForeColor = Theme.Text;
            label.BackColor = Theme.Card;
            return label;
        }

        private static ModernButton MakePresetButton(int x, int width)
        {
            ModernButton button = new ModernButton();
            button.Location = new Point(x, 50);
            button.Size = new Size(width, 66);
            button.BackColor = Theme.Card;
            button.NormalColor = Theme.CardDeep;
            button.HoverColor = Theme.Accent;
            button.PressColor = Theme.AccentDark;
            button.OutlineColor = Theme.AccentBright;
            button.CornerRadius = 10;
            button.Font = Theme.MakeFont(9.75f, FontStyle.Bold);
            return button;
        }

        private static CheckBox MakeCheckBox(int x, int y)
        {
            CheckBox box = new CheckBox();
            box.Location = new Point(x, y);
            box.AutoSize = true;
            box.Font = Theme.MakeFont(9.5f, FontStyle.Regular);
            box.ForeColor = Theme.Text;
            box.BackColor = Theme.Card;
            box.UseVisualStyleBackColor = false;
            box.Cursor = Cursors.Hand;
            return box;
        }

        // ---------- Localization ----------

        private void SetLanguage(string code)
        {
            if (lang == code)
            {
                UpdateLangButtons();
                return;
            }
            lang = code;
            ApplyLanguage();
        }

        private void ApplyLanguage()
        {
            banner.Subtitle = T("BannerSubtitle");
            lblSystemTitle.Text = T("SystemTitle");
            lblPresetsTitle.Text = T("PresetsTitle");
            lblPresetsHint.Text = T("PresetsHint");
            btnPreset4.Text = T("Preset4");
            btnPreset6.Text = T("Preset6");
            btnPreset8.Text = T("Preset8");
            btnPresetPotato.Text = T("PresetPotato");
            lblLaunchTitle.Text = T("LaunchTitle");
            chkSeriesS.Text = T("ChkSeriesS");
            chkLeve.Text = T("ChkLeve");
            chkIntro.Text = T("ChkIntro");
            lblGameDir.Text = T("GameDirLabel");
            btnBrowse.Text = T("Browse");
            btnMods.Text = T("ModsBtn");
            btnLogs.Text = T("LogsBtn");
            btnSafeExit.Text = T("ExitBtn");
            btnLaunch.Text = T("LaunchBtn");
            lblFooter.Text = T("Footer");

            UpdateLangButtons();
            UpdateHardwareLabels();
            UpdatePresetStatus();
        }

        private void UpdateLangButtons()
        {
            bool ru = lang != "en";
            StyleLangButton(btnLangRu, ru);
            StyleLangButton(btnLangEn, !ru);
        }

        private static void StyleLangButton(Button button, bool active)
        {
            if (active)
            {
                button.BackColor = Theme.AccentBright;
                button.ForeColor = Color.White;
                button.FlatAppearance.MouseOverBackColor = Theme.AccentBright;
            }
            else
            {
                button.BackColor = Theme.Card;
                button.ForeColor = Theme.SoftBlue;
                button.FlatAppearance.MouseOverBackColor = Theme.Accent;
            }
        }

        private void UpdatePresetStatus()
        {
            if (statusMode == 0)
            {
                lblPresetStatus.Text = T("PresetIdle");
                lblPresetStatus.ForeColor = Theme.Muted;
            }
            else if (statusMode == 1)
            {
                string name = statusPreset >= 0 && statusPreset < presets.Length ? presets[statusPreset].GetName(lang) : "";
                lblPresetStatus.Text = string.Format(T("PresetApplied"), name);
                lblPresetStatus.ForeColor = Theme.Success;
            }
            else if (statusMode == 2)
            {
                lblPresetStatus.Text = string.Format(T("PresetError"), statusError);
                lblPresetStatus.ForeColor = Theme.Danger;
            }
            else if (statusMode == 3)
            {
                lblPresetStatus.Text = T("Launching");
                lblPresetStatus.ForeColor = Theme.SoftBlue;
            }
            else if (statusMode == 4)
            {
                lblPresetStatus.Text = statusExitKey == "ExitError"
                    ? string.Format(T("ExitError"), statusError)
                    : T(statusExitKey);
                if (statusExitKey == "ExitError") lblPresetStatus.ForeColor = Theme.Danger;
                else if (statusExitKey == "ExitNone") lblPresetStatus.ForeColor = Theme.Muted;
                else if (statusExitKey == "ExitSent") lblPresetStatus.ForeColor = Theme.SoftBlue;
                else lblPresetStatus.ForeColor = Theme.Success;
            }
        }

        // ---------- Hardware detection ----------

        private void StartHardwareDetection()
        {
            hwReady = false;
            hwInfo = null;
            UpdateHardwareLabels();
            ThreadPool.QueueUserWorkItem(delegate
            {
                HwInfo info = null;
                try
                {
                    info = DetectHardware();
                }
                catch
                {
                    info = null;
                }
                try
                {
                    if (!IsDisposed && IsHandleCreated)
                    {
                        BeginInvoke(new Action(delegate { ApplyHardwareInfo(info); }));
                    }
                }
                catch (ObjectDisposedException) { }
                catch (InvalidOperationException) { }
            });
        }

        private void ApplyHardwareInfo(HwInfo info)
        {
            if (IsDisposed) return;
            hwInfo = info;
            hwReady = true;
            if (info != null && info.Leve)
            {
                chkLeve.Checked = true;
            }
            UpdateHardwareLabels();
        }

        private void UpdateHardwareLabels()
        {
            if (lblCpuVal == null) return;
            if (!hwReady)
            {
                lblCpuVal.Text = T("Detecting");
                lblGpuVal.Text = T("Detecting");
                lblJitVal.Text = T("Detecting");
                lblJitVal.ForeColor = Theme.SoftBlue;
                return;
            }
            if (hwInfo == null)
            {
                lblCpuVal.Text = T("Unknown");
                lblGpuVal.Text = T("Unknown");
                lblJitVal.Text = T("Unknown");
                lblJitVal.ForeColor = Theme.Muted;
                return;
            }

            string cpu = string.IsNullOrEmpty(hwInfo.CpuName) ? T("Unknown") : hwInfo.CpuName;
            if (hwInfo.Cores > 0 || hwInfo.Threads > 0)
            {
                cpu += " (" + hwInfo.Cores + "C / " + hwInfo.Threads + "T)";
            }
            lblCpuVal.Text = cpu;
            lblGpuVal.Text = string.IsNullOrEmpty(hwInfo.GpuName) ? T("Unknown") : hwInfo.GpuName;

            if (hwInfo.Avx2)
            {
                lblJitVal.Text = "Modern CPU (AVX2) -> JIT Auto-Off";
                lblJitVal.ForeColor = Theme.Success;
            }
            else
            {
                lblJitVal.Text = "Legacy CPU (No AVX2) -> JIT Enabled";
                lblJitVal.ForeColor = Theme.Warning;
            }
        }

        private static HwInfo DetectHardware()
        {
            HwInfo info = new HwInfo();
            bool avx2 = false;
            try
            {
                avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);
            }
            catch
            {
                avx2 = false;
            }
            info.Avx2 = avx2;

            try
            {
                using (ManagementObjectSearcher searcher = new ManagementObjectSearcher(
                    "SELECT Name, NumberOfCores, NumberOfLogicalProcessors FROM Win32_Processor"))
                {
                    ManagementObjectCollection results = searcher.Get();
                    foreach (ManagementObject mo in results)
                    {
                        object nameObj = mo["Name"];
                        if (nameObj != null)
                        {
                            info.CpuName = CleanName(Convert.ToString(nameObj));
                            info.Cores = ToInt(mo["NumberOfCores"]);
                            info.Threads = ToInt(mo["NumberOfLogicalProcessors"]);
                            break;
                        }
                    }
                    results.Dispose();
                }
            }
            catch
            {
            }

            List<string> gpuNames = new List<string>();
            try
            {
                using (ManagementObjectSearcher searcher = new ManagementObjectSearcher("SELECT Name FROM Win32_VideoController"))
                {
                    ManagementObjectCollection results = searcher.Get();
                    foreach (ManagementObject mo in results)
                    {
                        object nameObj = mo["Name"];
                        string name = nameObj == null ? null : CleanName(Convert.ToString(nameObj));
                        if (!string.IsNullOrEmpty(name)) gpuNames.Add(name);
                    }
                    results.Dispose();
                }
            }
            catch
            {
            }

            info.GpuName = PickGpu(gpuNames);
            info.Leve = IsPascalOrOlderGpu(info.GpuName);
            return info;
        }

        private static string CleanName(string name)
        {
            if (name == null) return null;
            return Regex.Replace(name, @"\s+", " ").Trim();
        }

        private static int ToInt(object value)
        {
            if (value == null) return 0;
            try
            {
                return Convert.ToInt32(value);
            }
            catch
            {
                return 0;
            }
        }

        private static string PickGpu(List<string> names)
        {
            if (names == null || names.Count == 0) return null;
            string[] preferred = new string[] { "NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO", "RADEON", "AMD" };
            for (int p = 0; p < preferred.Length; p++)
            {
                for (int i = 0; i < names.Count; i++)
                {
                    if (names[i].ToUpperInvariant().Contains(preferred[p])) return names[i];
                }
            }
            string[] blocked = new string[] { "MICROSOFT BASIC", "REMOTE DISPLAY", "VIRTUAL", "VMWARE", "PARALLELS" };
            for (int i = 0; i < names.Count; i++)
            {
                string upper = names[i].ToUpperInvariant();
                bool bad = false;
                for (int b = 0; b < blocked.Length; b++)
                {
                    if (upper.Contains(blocked[b]))
                    {
                        bad = true;
                        break;
                    }
                }
                if (!bad) return names[i];
            }
            return names[0];
        }

        private static bool IsPascalOrOlderGpu(string name)
        {
            if (string.IsNullOrEmpty(name)) return false;
            string upper = name.ToUpperInvariant();
            Match match = Regex.Match(upper, @"\b(?:GTX|GTS|GT)\s*(\d{3,4})\b");
            if (!match.Success) return false;
            int model;
            if (!int.TryParse(match.Groups[1].Value, out model)) return false;
            if (model >= 1000 && model < 1100) return true; // GTX 10xx (Pascal) and GT 10xx
            if (model < 1000) return true;                  // GTX 9xx, 7xx, 6xx, 5xx, 4xx and older
            return false;                                   // GTX 16xx (Turing), RTX 20xx/30xx/40xx/50xx
        }

        // ---------- Game folder ----------

        private void LoadGameDir()
        {
            try
            {
                string path = Path.Combine(rootDir, "game-dir.txt");
                if (!File.Exists(path)) return;
                string text;
                using (StreamReader reader = new StreamReader(path, Encoding.UTF8, true))
                {
                    text = reader.ReadToEnd();
                }
                text = text.Trim().TrimStart('\uFEFF');
                int nl = text.IndexOfAny(new char[] { '\r', '\n' });
                if (nl >= 0) text = text.Substring(0, nl).Trim();
                txtGameDir.Text = text;
            }
            catch
            {
            }
        }

        private bool SaveGameDir(bool showError)
        {
            try
            {
                string value = txtGameDir.Text.Trim();
                File.WriteAllText(Path.Combine(rootDir, "game-dir.txt"), value + "\r\n", new UTF8Encoding(false));
                return true;
            }
            catch (Exception ex)
            {
                if (showError)
                {
                    MessageBox.Show(this, ex.Message, "Silnik-16", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                }
                return false;
            }
        }

        private void BrowseGameDir()
        {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog())
            {
                dialog.Description = T("BrowseDesc");
                dialog.ShowNewFolderButton = true;
                string current = txtGameDir.Text.Trim();
                if (current.Length > 0 && Directory.Exists(current)) dialog.SelectedPath = current;
                if (dialog.ShowDialog(this) == DialogResult.OK)
                {
                    txtGameDir.Text = dialog.SelectedPath;
                    SaveGameDir(true);
                }
            }
        }

        // ---------- Presets ----------

        private void ApplyPreset(int index)
        {
            try
            {
                Preset preset = presets[index];
                string optionsPath = Path.Combine(rootDir, "options.ini");
                string settingsDir = Path.Combine(Path.Combine(rootDir, "data"), "7952987A");
                string settingsPath = Path.Combine(settingsDir, "settings.ini");

                IniFile optionsIni = IniFile.Load(optionsPath);
                IniFile settingsIni = IniFile.Load(settingsPath);

                for (int i = 0; i < preset.Options.Length; i++)
                {
                    optionsIni.SetValue(preset.Options[i].Section, preset.Options[i].Key, preset.Options[i].Value);
                }
                for (int i = 0; i < preset.Settings.Length; i++)
                {
                    settingsIni.SetValue(preset.Settings[i].Section, preset.Settings[i].Key, preset.Settings[i].Value);
                }

                if (!Directory.Exists(settingsDir)) Directory.CreateDirectory(settingsDir);
                optionsIni.Save(optionsPath);
                settingsIni.Save(settingsPath);

                potatoPresetActive = index == 3;
                if (potatoPresetActive) chkLeve.Checked = true;

                statusMode = 1;
                statusPreset = index;
                statusError = "";
            }
            catch (Exception ex)
            {
                statusMode = 2;
                statusError = ex.Message;
            }
            UpdatePresetStatus();
        }

        // ---------- Actions ----------

        private void OpenFolder(string path)
        {
            try
            {
                if (!Directory.Exists(path)) Directory.CreateDirectory(path);
                ProcessStartInfo info = new ProcessStartInfo();
                info.FileName = "explorer.exe";
                info.Arguments = "\"" + path + "\"";
                info.UseShellExecute = false;
                Process.Start(info);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.Message, "Silnik-16", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        }

        private void SafeExitGame()
        {
            Process[] processes = Process.GetProcessesByName("aura");
            if (processes.Length == 0)
            {
                statusMode = 4;
                statusExitKey = "ExitNone";
                statusError = "";
                UpdatePresetStatus();
                return;
            }

            statusMode = 4;
            statusExitKey = "ExitSent";
            statusError = "";
            UpdatePresetStatus();
            lblPresetStatus.Refresh();

            bool forced = false;
            string error = null;
            Cursor previousCursor = Cursor;
            try
            {
                Cursor = Cursors.WaitCursor;
                for (int i = 0; i < processes.Length; i++)
                {
                    Process process = processes[i];
                    try
                    {
                        if (process.HasExited) continue;

                        try
                        {
                            process.CloseMainWindow();
                        }
                        catch
                        {
                        }

                        if (!process.WaitForExit(4000))
                        {
                            try
                            {
                                if (!process.HasExited)
                                {
                                    process.Kill();
                                    forced = true;
                                    process.WaitForExit(2000);
                                }
                            }
                            catch (Exception ex)
                            {
                                if (error == null) error = ex.Message;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        if (error == null) error = ex.Message;
                    }
                    finally
                    {
                        process.Dispose();
                    }
                }
            }
            finally
            {
                Cursor = previousCursor;
            }

            if (error != null)
            {
                statusExitKey = "ExitError";
                statusError = error;
            }
            else
            {
                statusExitKey = forced ? "ExitForced" : "ExitClosed";
                statusError = "";
            }
            UpdatePresetStatus();
        }

        // Potato preset: the launch script raises aura to AboveNormal right after Start-Process,
        // so keep re-applying High briefly to win that race, then let the thread end.
        private static void BoostGamePriority()
        {
            Thread thread = new Thread(delegate()
            {
                try
                {
                    DateTime deadline = DateTime.UtcNow.AddSeconds(120);
                    DateTime boostedAt = DateTime.MinValue;
                    while (DateTime.UtcNow < deadline)
                    {
                        Process[] processes = Process.GetProcessesByName("aura");
                        try
                        {
                            for (int i = 0; i < processes.Length; i++)
                            {
                                Process process = processes[i];
                                try
                                {
                                    if (process.HasExited) continue;
                                    if (process.PriorityClass != ProcessPriorityClass.High)
                                    {
                                        process.PriorityClass = ProcessPriorityClass.High;
                                    }
                                    if (boostedAt == DateTime.MinValue) boostedAt = DateTime.UtcNow;
                                }
                                catch
                                {
                                }
                                finally
                                {
                                    process.Dispose();
                                }
                            }
                        }
                        catch
                        {
                        }
                        if (boostedAt != DateTime.MinValue && (DateTime.UtcNow - boostedAt).TotalSeconds >= 3.0) break;
                        Thread.Sleep(250);
                    }
                }
                catch
                {
                }
            });
            thread.IsBackground = true;
            thread.Start();
        }

        private void LaunchGame()
        {
            string gameDir = txtGameDir.Text.Trim();
            if (gameDir.Length == 0)
            {
                MessageBox.Show(this, T("EnterGameDir"), "Silnik-16", MessageBoxButtons.OK, MessageBoxIcon.Information);
                txtGameDir.Focus();
                return;
            }

            string script = Path.Combine(Path.Combine(rootDir, "bin"), "launch-aura.ps1");
            if (!File.Exists(script))
            {
                MessageBox.Show(this, string.Format(T("ScriptMissing"), script), "Silnik-16", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            if (!SaveGameDir(true)) return;

            StringBuilder args = new StringBuilder();
            args.Append("-NoProfile -ExecutionPolicy Bypass -File \"");
            args.Append(script);
            args.Append("\"");
            if (chkSeriesS.Checked) args.Append(" -SeriesS");
            if (chkLeve.Checked) args.Append(" -Leve");
            if (chkIntro.Checked) args.Append(" -Intro");

            try
            {
                ProcessStartInfo info = new ProcessStartInfo();
                info.FileName = "powershell.exe";
                info.Arguments = args.ToString();
                info.WorkingDirectory = rootDir;
                info.UseShellExecute = false;
                Process.Start(info);
                if (potatoPresetActive) BoostGamePriority();

                statusMode = 3;
                statusError = "";
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, string.Format(T("LaunchFailed"), ex.Message), "Silnik-16", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            UpdatePresetStatus();
        }
    }
}
