import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

export type Schema = boolean | { [keyword: string]: unknown };

export interface SchemaError {
  path: string;
  keyword: string;
  message: string;
}

export const SUPPORTED_KEYWORDS = new Set([
  "$schema", "$id", "$ref", "$defs", "title", "description", "$comment", "examples", "default", "readOnly", "writeOnly", "deprecated",
  "type", "enum", "const", "properties", "required", "additionalProperties", "items", "prefixItems", "minItems", "maxItems",
  "uniqueItems", "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
  "anyOf", "oneOf", "allOf", "not", "minProperties", "maxProperties", "propertyNames", "format",
]);

const DIALECT = "https://json-schema.org/draft/2020-12/schema";

function typeOf(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (typeof value === "number") return Number.isInteger(value) ? "integer" : "number";
  return typeof value;
}

function matchesType(value: unknown, expected: string): boolean {
  const actual = typeOf(value);
  if (expected === "number") return actual === "number" || actual === "integer";
  return actual === expected;
}

function deepEqual(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (typeof left !== typeof right || left === null || right === null) return false;
  if (Array.isArray(left)) return Array.isArray(right) && left.length === right.length && left.every((item, i) => deepEqual(item, right[i]));
  if (typeof left === "object") {
    const leftKeys = Object.keys(left as object).sort();
    const rightKeys = Object.keys(right as object).sort();
    return deepEqual(leftKeys, rightKeys) && leftKeys.every((key) => deepEqual((left as Record<string, unknown>)[key], (right as Record<string, unknown>)[key]));
  }
  return false;
}

export class SchemaRegistry {
  private readonly schemas = new Map<string, Schema>();
  private readonly patternCache = new Map<string, RegExp>();

  register(schema: Schema): void {
    if (typeof schema === "boolean" || typeof schema.$id !== "string") throw new Error("registered schemas require $id");
    if (schema.$schema !== DIALECT) throw new Error(`schema ${schema.$id} must declare ${DIALECT}`);
    if (this.schemas.has(schema.$id)) throw new Error("duplicate schema id");
    this.assertKeywords(schema, schema.$id);
    this.schemas.set(schema.$id, schema);
  }

  ids(): string[] {
    return [...this.schemas.keys()].sort();
  }

  get(id: string): Schema | undefined {
    return this.schemas.get(id);
  }

  private assertKeywords(schema: Schema, location: string): void {
    if (typeof schema === "boolean") return;
    if (!schema || typeof schema !== "object" || Array.isArray(schema)) throw new Error("invalid schema at " + location);
    const types = ["object", "array", "null", "string", "boolean", "number", "integer"];
    if (schema.type !== undefined) {
      const declared = Array.isArray(schema.type) ? schema.type : [schema.type];
      if (!declared.length || declared.some(t => !types.includes(t))) throw new Error("invalid type at " + location);
    }
    if (schema.required !== undefined && (!Array.isArray(schema.required) || schema.required.some(k => typeof k !== "string")))
      throw new Error("invalid required at " + location);
    if (typeof schema.pattern === "string") this.pattern(schema.pattern);
    for (const [keyword, value] of Object.entries(schema)) {
      if (!SUPPORTED_KEYWORDS.has(keyword)) throw new Error(`unsupported keyword "${keyword}" in ${location}`);
      if (keyword === "properties" || keyword === "$defs") for (const [name, sub] of Object.entries(value as Record<string, Schema>)) this.assertKeywords(sub, `${location}/${keyword}/${name}`);
      if (["items", "additionalProperties", "not", "propertyNames"].includes(keyword) && typeof value === "object") this.assertKeywords(value as Schema, `${location}/${keyword}`);
      if (["anyOf", "oneOf", "allOf", "prefixItems"].includes(keyword)) (value as Schema[]).forEach((sub, i) => this.assertKeywords(sub, `${location}/${keyword}/${i}`));
    }
  }

  private resolve(ref: string, root: Schema): { schema: Schema; root: Schema } {
    const [base, fragment] = ref.split("#");
    const target = base ? this.schemas.get(base) : root;
    if (target === undefined) throw new Error(`unresolved $ref ${ref}`);
    if (!fragment) return { schema: target, root: target };
    let node: unknown = target;
    for (const part of fragment.split("/").filter(Boolean)) node = (node as Record<string, unknown>)[decodeURIComponent(part)];
    if (node === undefined) throw new Error(`unresolved $ref ${ref}`);
    return { schema: node as Schema, root: target };
  }

  private pattern(source: string): RegExp {
    let compiled = this.patternCache.get(source);
    if (!compiled) {
      compiled = new RegExp(source, "u");
      this.patternCache.set(source, compiled);
    }
    return compiled;
  }

  validate(schemaId: string, value: unknown): SchemaError[] {
    const schema = this.schemas.get(schemaId);
    if (schema === undefined) throw new Error(`unknown schema ${schemaId}`);
    return this.validateInline(schema, value);
  }

  validateInline(schema: Schema, value: unknown): SchemaError[] {
    const errors: SchemaError[] = [];
    this.check(schema, schema, value, "", errors);
    return errors;
  }

  private check(schema: Schema, root: Schema, value: unknown, path: string, errors: SchemaError[]): void {
    if (schema === true) return;
    if (schema === false) {
      errors.push({ path, keyword: "false", message: "schema forbids any value" });
      return;
    }
    const push = (keyword: string, message: string) => errors.push({ path: path || "/", keyword, message });
    if (typeof schema.$ref === "string") {
      const resolved = this.resolve(schema.$ref, root);
      this.check(resolved.schema, resolved.root, value, path, errors);
    }
    if (schema.type !== undefined) {
      const types = Array.isArray(schema.type) ? (schema.type as string[]) : [schema.type as string];
      if (!types.some((type) => matchesType(value, type))) {
        push("type", `expected ${types.join("|")}, received ${typeOf(value)}`);
        return;
      }
    }
    if (schema.enum !== undefined && !(schema.enum as unknown[]).some((option) => deepEqual(option, value))) push("enum", "value not in enumeration");
    if (schema.const !== undefined && !deepEqual(schema.const, value)) push("const", "value does not equal const");
    if (typeof value === "string") {
      const length = [...value].length;
      if (typeof schema.minLength === "number" && length < schema.minLength) push("minLength", `length ${length} < ${schema.minLength}`);
      if (typeof schema.maxLength === "number" && length > schema.maxLength) push("maxLength", `length ${length} > ${schema.maxLength}`);
      if (typeof schema.pattern === "string" && !this.pattern(schema.pattern).test(value)) push("pattern", `does not match ${schema.pattern}`);
    }
    if (typeof value === "number") {
      if (typeof schema.minimum === "number" && value < schema.minimum) push("minimum", `${value} < ${schema.minimum}`);
      if (typeof schema.maximum === "number" && value > schema.maximum) push("maximum", `${value} > ${schema.maximum}`);
      if (typeof schema.exclusiveMinimum === "number" && value <= schema.exclusiveMinimum) push("exclusiveMinimum", `${value} <= ${schema.exclusiveMinimum}`);
      if (typeof schema.exclusiveMaximum === "number" && value >= schema.exclusiveMaximum) push("exclusiveMaximum", `${value} >= ${schema.exclusiveMaximum}`);
    }
    if (Array.isArray(value)) {
      if (typeof schema.minItems === "number" && value.length < schema.minItems) push("minItems", `${value.length} < ${schema.minItems}`);
      if (typeof schema.maxItems === "number" && value.length > schema.maxItems) push("maxItems", `${value.length} > ${schema.maxItems}`);
      if (schema.uniqueItems === true) {
        for (let i = 0; i < value.length; i++) for (let j = i + 1; j < value.length; j++) if (deepEqual(value[i], value[j])) push("uniqueItems", `items ${i} and ${j} are equal`);
      }
      const prefix = (schema.prefixItems as Schema[] | undefined) ?? [];
      prefix.forEach((sub, i) => i < value.length && this.check(sub, root, value[i], `${path}/${i}`, errors));
      if (schema.items !== undefined) for (let i = prefix.length; i < value.length; i++) this.check(schema.items as Schema, root, value[i], `${path}/${i}`, errors);
    }
    if (typeOf(value) === "object") {
      const record = value as Record<string, unknown>;
      const keys = Object.keys(record);
      if (typeof schema.minProperties === "number" && keys.length < schema.minProperties) push("minProperties", `${keys.length} < ${schema.minProperties}`);
      if (typeof schema.maxProperties === "number" && keys.length > schema.maxProperties) push("maxProperties", `${keys.length} > ${schema.maxProperties}`);
      for (const name of (schema.required as string[] | undefined) ?? []) if (!Object.hasOwn(record, name)) push("required", `missing property "${name}"`);
      const properties = (schema.properties as Record<string, Schema> | undefined) ?? {};
      for (const key of keys) {
        if (schema.propertyNames !== undefined) this.check(schema.propertyNames as Schema, root, key, `${path}/${key}`, errors);
        if (Object.hasOwn(properties, key)) this.check(properties[key], root, record[key], `${path}/${key}`, errors);
        else if (schema.additionalProperties !== undefined) {
          if (schema.additionalProperties === false) push("additionalProperties", `unexpected property "${key}"`);
          else this.check(schema.additionalProperties as Schema, root, record[key], `${path}/${key}`, errors);
        }
      }
    }
    if (Array.isArray(schema.allOf)) for (const sub of schema.allOf as Schema[]) this.check(sub, root, value, path, errors);
    if (Array.isArray(schema.anyOf)) {
      const passing = (schema.anyOf as Schema[]).some((sub) => {
        const scratch: SchemaError[] = [];
        this.check(sub, root, value, path, scratch);
        return scratch.length === 0;
      });
      if (!passing) push("anyOf", "no subschema matched");
    }
    if (Array.isArray(schema.oneOf)) {
      const count = (schema.oneOf as Schema[]).filter((sub) => {
        const scratch: SchemaError[] = [];
        this.check(sub, root, value, path, scratch);
        return scratch.length === 0;
      }).length;
      if (count !== 1) push("oneOf", `${count} subschemas matched, expected exactly 1`);
    }
    if (schema.not !== undefined) {
      const scratch: SchemaError[] = [];
      this.check(schema.not as Schema, root, value, path, scratch);
      if (scratch.length === 0) push("not", "value matched forbidden schema");
    }
  }
}

export function loadSchemaDirectory(directory: string): SchemaRegistry {
  const registry = new SchemaRegistry();
  for (const file of readdirSync(directory).filter((name) => name.endsWith(".schema.json")).sort()) {
    registry.register(JSON.parse(readFileSync(join(directory, file), "utf8")) as Schema);
  }
  return registry;
}
