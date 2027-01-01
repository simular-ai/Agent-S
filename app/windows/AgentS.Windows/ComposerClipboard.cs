using AgentS.Core;
using Microsoft.UI.Xaml.Controls;
using global::Windows.ApplicationModel.DataTransfer;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private static async Task PasteComposerLinks(TextBox box, TextControlPasteEventArgs args, DataPackageView content, Func<bool> isCurrent)
    {
        if (!content.Contains(StandardDataFormats.Html)) return;
        args.Handled = true;

        string draft = box.Text;
        int start = box.SelectionStart, count = box.SelectionLength;
        string? replacement = null;
        try
        {
            string html = HtmlFormatHelper.GetStaticFragment(await content.GetHtmlFormatAsync());
            replacement = ComposerClipboard.LinkedText(html);
        }
        catch (Exception error) when (error is ArgumentException or System.Runtime.InteropServices.COMException)
        {
            // Clipboard providers may expose an HTML format that cannot be read or parsed.
        }
        if (replacement is null && content.Contains(StandardDataFormats.Text))
        {
            try { replacement = await content.GetTextAsync(); }
            catch (System.Runtime.InteropServices.COMException) { return; }
        }

        if (replacement is null || !isCurrent() || box.Text != draft || box.SelectionStart != start || box.SelectionLength != count) return;
        box.SelectedText = replacement;
        int inserted = box.Text.Length - (draft.Length - count);
        box.Select(Math.Clamp(start + inserted, 0, box.Text.Length), 0);
    }
}
