# GitHub context

In a macOS chat, open **Context** → **Settings** → **Connect GitHub**. Create a fine-grained
personal access token for the repositories you want to use, with read-only **Issues** and
**Pull requests** permissions. Paste the token into Agent S, then add each repository as
`owner/repository`. Agent S stores the token in Keychain.

A fine-grained token belongs to one resource owner. To read an organization's private repositories,
create the token with that organization as its owner rather than your own account, or GitHub answers
`404` for those repositories. The Windows connector's **Organization (optional)** field does that:
typing an organization opens the token form with `target_name=<organization>` so the token is created
for it, keeps the name for next time, and suggests `organization/repository` when adding repositories.
Connecting then needs no paste: while the dialog asks for a token it reads a copied `github_pat_…`
from the clipboard, and it lists the repositories the token can read, so adding one is picking from the list
rather than typing `owner/name` and finding out from a `404` that the token belonged to the wrong owner.

This Mac agents can use `github_context` to list added repositories, read recent issues and
pull requests, or open one by repository and number. In Codex, the tool is registered when a
new conversation starts.

The connector reads GitHub on demand. Issue and pull request text goes to the model provider
when an agent reads it. Removing a repository stops new reads through the connector.
Disconnecting removes the token and repository list. Earlier tool reads remain subject to
the conversation and model provider’s retention.
