// DeepSeek resolves profile plugins relative to DSH_HOME, outside the installed runtime.
// Resolve its official packages from the bundled or explicitly selected CLI instead.
import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';
import { sep } from 'node:path';

const profile = pathToFileURL(process.env.DSH_HOME + sep).href;
const entry = pathToFileURL(process.argv[1]).href;
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@deepseek-ai/') && context.parentURL?.startsWith(profile)) {
      return nextResolve(specifier, { ...context, parentURL: entry });
    }
    return nextResolve(specifier, context);
  },
});
