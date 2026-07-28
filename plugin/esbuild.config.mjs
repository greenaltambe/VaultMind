import esbuild from "esbuild";
import process from "process";

const prod = process.argv[2] === "production";

const options = {
	entryPoints: ["main.ts"],
	bundle: true,
	external: ["obsidian"],
	format: "cjs",
	target: "es6",
	logLevel: "info",
	sourcemap: prod ? false : "inline",
	outfile: "main.js",
};

if (prod) {
	await esbuild.build(options);
	process.exit(0);
} else {
	const context = await esbuild.context(options);
	await context.watch();
}
