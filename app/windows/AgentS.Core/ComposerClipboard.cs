using System.Text;
using AngleSharp.Dom;
using AngleSharp.Html.Parser;

namespace AgentS.Core;

/// <summary>Converts clipboard HTML to plain chat text with Markdown links. It never loads external resources.</summary>
public static class ComposerClipboard
{
    private static readonly HashSet<string> Blocks =
        ["address", "blockquote", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre", "section", "table", "tr", "ul"];

    public static string? LinkedText(string html)
    {
        if (html.Length is 0 or > 1_000_000) return null;
        var document = new HtmlParser().ParseDocument(html);
        if (document.Body is null) return null;

        var output = new StringBuilder();
        bool found = false;
        bool space = false;
        var nodes = new Stack<(INode Node, bool After)>();
        nodes.Push((document.Body, false));
        while (nodes.TryPop(out var visit))
        {
            if (visit.Node is IText text)
            {
                AppendText(text.Data);
                continue;
            }
            if (visit.Node is not IElement element) continue;
            var tag = element.LocalName;
            if (tag is "script" or "style" or "template" or "noscript" || element.HasAttribute("hidden")) continue;
            if (tag == "br" || Blocks.Contains(tag)) Break();
            if (visit.After || tag == "br") continue;
            if (tag == "a" && Markdown.SafeLink(element.GetAttribute("href")) is { } url &&
                element.TextContent.Trim() is { Length: > 0 } label)
            {
                if (space && output.Length > 0 && output[^1] != '\n') output.Append(' ');
                space = false;
                var destination = url.AbsoluteUri.Replace("(", "%28", StringComparison.Ordinal).Replace(")", "%29", StringComparison.Ordinal);
                output.Append('[').Append(Escape(label)).Append("](<").Append(destination).Append(">)");
                found = true;
                continue;
            }
            if (Blocks.Contains(tag)) nodes.Push((element, true));
            for (var child = element.LastChild; child is not null; child = child.PreviousSibling) nodes.Push((child, false));
        }

        return found ? output.ToString().TrimEnd() : null;

        void Break()
        {
            space = false;
            if (output.Length > 0 && output[^1] != '\n') output.Append('\n');
        }

        void AppendText(string value)
        {
            foreach (char character in value)
            {
                if (char.IsWhiteSpace(character)) { space = true; continue; }
                if (space && output.Length > 0 && output[^1] != '\n') output.Append(' ');
                space = false;
                output.Append(character);
            }
        }
    }

    private static string Escape(string label)
    {
        var escaped = new StringBuilder(label.Length);
        foreach (char character in label)
        {
            if ("\\[]*_`~<>&".Contains(character)) escaped.Append('\\');
            escaped.Append(char.IsWhiteSpace(character) ? ' ' : character);
        }
        return escaped.ToString();
    }
}
