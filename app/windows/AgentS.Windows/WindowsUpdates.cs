using System.Text.RegularExpressions;
using Velopack;
using Velopack.Logging;
using Velopack.Sources;

namespace AgentS.Windows;

internal sealed class WindowsUpdates : GithubSource
{
    private const string PackageId = "AgentS";
    private const string Repository = "https://github.com/simular-ai/Agent-S";
    private static readonly Regex PackageName = new(@"\AAgentS-[a-zA-Z0-9._-]+-full\.nupkg\z");

    private WindowsUpdates() : base(Repository, accessToken: null, prerelease: false) { }

    internal static UpdateManager? ForInstalledApp()
    {
        if (!AppIdentity.IsRelease) return null;
        var manager = new UpdateManager(new WindowsUpdates(), new UpdateOptions
        {
            MaximumDeltasBeforeFallback = -1,
        });
        return manager.IsInstalled && !manager.IsPortable && manager.AppId == PackageId ? manager : null;
    }

    /// <summary>
    /// Development-only preview of the update UI: set <c>AGENT_S_UPDATE_PREVIEW</c> to a version (for example
    /// 9.9.9) and optionally <c>AGENT_S_UPDATE_PREVIEW_NOTES</c> to Markdown notes. Release builds ignore it,
    /// and a preview cannot install anything.
    /// </summary>
    internal static UpdateInfo? PreviewForDevelopment()
    {
        if (AppIdentity.IsRelease) return null;
        if (!SemanticVersion.TryParse(Environment.GetEnvironmentVariable("AGENT_S_UPDATE_PREVIEW") ?? "", out var version))
            return null;
        return new UpdateInfo(new VelopackAsset
        {
            PackageId = PackageId,
            Version = version,
            Type = VelopackAssetType.Full,
            FileName = $"{PackageId}-{version}-win-x64-full.nupkg",
            NotesMarkdown = Environment.GetEnvironmentVariable("AGENT_S_UPDATE_PREVIEW_NOTES")
                ?? "## What's new\n\n- The header now shows **Update available** while a release is waiting.\n- It shows the version, notes and **Install and restart**.",
        }, false, null, []);
    }

    public override async Task<VelopackAssetFeed> GetReleaseFeed(IVelopackLogger logger, string? appId,
        string channel, Guid? stagingId = null, VelopackAsset? latestLocalRelease = null)
    {
        var feed = await base.GetReleaseFeed(logger, appId, channel, stagingId, latestLocalRelease);
        return feed with
        {
            Assets = feed.Assets.Where(asset => asset is GitBaseAsset entry
                && asset.PackageId == PackageId && asset.Type == VelopackAssetType.Full
                && HasExpectedPackageName(asset)
                && asset.SHA256 is { Length: 64 } hash && hash.All(Uri.IsHexDigit)
                && entry.Release.Assets.Any(file => file.Name == asset.FileName + ".cat")).ToArray(),
        };
    }

    public override async Task DownloadReleaseEntry(IVelopackLogger logger, VelopackAsset release,
        string localFile, Action<int> progress, CancellationToken cancelToken)
    {
        if (release is not GitBaseAsset entry || release.PackageId != PackageId
            || release.Type != VelopackAssetType.Full || !HasExpectedPackageName(release))
            throw new InvalidDataException("Invalid Agent S update package.");

        // Validate the entire package before Velopack can extract its updater or any bundled code.
        var staging = Directory.CreateTempSubdirectory("agent-s-update-");
        try
        {
            var payload = staging.CreateSubdirectory("payload");
            var package = Path.Combine(payload.FullName, release.FileName);
            var catalog = Path.Combine(staging.FullName, "update.cat");
            var catalogUrl = GetAssetUrlFromName(entry.Release, release.FileName + ".cat");
            await Downloader.DownloadFile(catalogUrl, catalog, _ => { },
                GetRequestHeaders("application/octet-stream"), cancelToken: cancelToken);
            await base.DownloadReleaseEntry(logger, release, package, progress, cancelToken);
            await UpdateCatalog.Verify(package, catalog, cancelToken);
            File.Move(package, localFile);
        }
        finally { staging.Delete(recursive: true); }
    }

    private static bool HasExpectedPackageName(VelopackAsset asset) =>
        asset.FileName is { Length: < 160 } name && PackageName.IsMatch(name)
        && name.StartsWith($"{PackageId}-{asset.Version}-", StringComparison.Ordinal);
}
