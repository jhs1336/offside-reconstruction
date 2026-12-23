/** The API's own description of its routes, as far as the API page needs it. */
export interface Schema {
  readonly $ref?: string;
  readonly type?: string;
  readonly default?: unknown;
  readonly const?: unknown;
  readonly enum?: readonly unknown[];
  readonly anyOf?: readonly Schema[];
  readonly oneOf?: readonly Schema[];
  readonly allOf?: readonly Schema[];
  readonly properties?: Readonly<Record<string, Schema>>;
  readonly required?: readonly string[];
  readonly minItems?: number;
  readonly prefixItems?: readonly Schema[];
  readonly items?: Schema;
}
export interface Parameter {
  readonly name: string;
  readonly in: 'path' | 'query' | 'header' | 'cookie';
  readonly required?: boolean;
  readonly schema?: Schema;
}
interface RawOperation {
  readonly summary?: string;
  readonly description?: string;
  readonly tags?: readonly string[];
  readonly parameters?: readonly Parameter[];
  readonly requestBody?: { readonly content?: Readonly<Record<string, { readonly schema?: Schema }>> };
}
export interface OpenApi {
  readonly paths: Readonly<Record<string, Readonly<Record<string, RawOperation>>>>;
  readonly components?: { readonly schemas?: Readonly<Record<string, Schema>> };
}

export interface Operation {
  readonly id: string;
  readonly method: string;
  readonly path: string;
  readonly text: string;
  readonly group: string;
  readonly parameters: readonly Parameter[];
  readonly body: Schema | null;
}

const METHODS = ['get', 'post', 'put', 'patch', 'delete'];

export function operationsOf(api: OpenApi): readonly Operation[] {
  return Object.entries(api.paths).flatMap(([path, methods]) =>
    METHODS.filter((m) => m in methods).map((m) => {
      const raw = methods[m];
      return {
        id: `${m} ${path}`,
        method: m.toUpperCase(),
        path,
        text: raw.description ?? raw.summary ?? '',
        group: raw.tags?.[0] ?? 'other',
        parameters: (raw.parameters ?? []).filter((p) => p.in === 'path' || p.in === 'query'),
        body: raw.requestBody?.content?.['application/json']?.schema ?? null,
      };
    }),
  );
}

/** The least a schema accepts, to start from: its defaults, its first choices, and only what is required. */
export function sample(schema: Schema, api: OpenApi, depth = 0): unknown {
  if (schema.default !== undefined) return schema.default;
  if (schema.const !== undefined) return schema.const;
  if (schema.enum) return schema.enum[0];
  if (depth > 6) return null;
  if (schema.$ref) return sample(api.components?.schemas?.[schema.$ref.split('/').pop()!] ?? {}, api, depth + 1);
  const choices = schema.anyOf ?? schema.oneOf ?? schema.allOf;
  if (choices) return sample(choices.find((c) => c.type !== 'null') ?? {}, api, depth + 1);
  switch (schema.type) {
    case 'object':
      return Object.fromEntries((schema.required ?? []).map((name) => [name, sample(schema.properties?.[name] ?? {}, api, depth + 1)]));
    case 'array':
      return schema.prefixItems
        ? schema.prefixItems.map((s) => sample(s, api, depth + 1))
        : Array.from({ length: schema.minItems ?? 0 }, () => sample(schema.items ?? {}, api, depth + 1));
    case 'integer':
    case 'number':
      return 0;
    case 'boolean':
      return false;
    case 'string':
      return '';
    default:
      return null;
  }
}

/** The address with its parameters filled in; empty query values are left out. */
export function fillPath(path: string, parameters: readonly Parameter[], values: Readonly<Record<string, string>>): string {
  const filled = path.replace(/\{([^}:]+)(:path)?\}/g, (_, name: string) => encodeURIComponent(values[name] ?? ''));
  const query = new URLSearchParams();
  for (const p of parameters) if (p.in === 'query' && values[p.name]) query.set(p.name, values[p.name]);
  return query.size > 0 ? `${filled}?${query}` : filled;
}
