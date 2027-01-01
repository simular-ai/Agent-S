import SwiftUI

struct MessageDraftEditor<Fields: View, Actions: View, Status: View>: View {
    let title: String
    let bodyLabel: String
    @Binding var text: String
    var isLocked = false
    var compact = false
    @ViewBuilder var fields: Fields
    @ViewBuilder var actions: Actions
    @ViewBuilder var status: Status

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 8 : 10) {
            Text(verbatim: title).font(.callout.weight(.semibold))
            fields
            if compact && isLocked {
                Text(verbatim: text)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityLabel(Text(verbatim: bodyLabel))
            } else if compact {
                TextField(bodyLabel, text: $text, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(2...5)
                    .padding(6)
                    .border(Theme.hairline)
            } else {
                TextEditor(text: $text)
                    .font(.body)
                    .accessibilityLabel(Text(verbatim: bodyLabel))
                    .frame(minHeight: 120, idealHeight: 160, maxHeight: 240)
                    .border(Theme.hairline)
                    .disabled(isLocked)
            }
            HStack { actions }
            status
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.hairline).allowsHitTesting(false) }
    }
}
