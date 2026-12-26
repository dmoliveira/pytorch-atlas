import { createServer } from "node:http";
import { once } from "node:events";
import { pathToFileURL } from "node:url";
import sirv from "sirv";

// Mirror byte-range requests on Pages so metadata and seeking need only
// part of a film. Tests use a free loopback port, including in parallel CI.
export async function preview(port = 0) {
  const server = createServer(sirv("docs", { dev: true }));
  server.listen(port, "127.0.0.1");
  await once(server, "listening");
  const url = "http://127.0.0.1:" + server.address().port + "/";
  return { server, url };
}
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const { url } = await preview(8080);
  console.log("Serving PyTorch Atlas at", url);
}
