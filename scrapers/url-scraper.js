const BASE_URL = "https://bringatrailer.com/wp-json/bringatrailer/1.0/data/keyword-filter";
const OUTPUT_FILE = "data/urls/latest_listings.json";
// ~32 items/page, BaT doesn't allow higher page counts than 300 in either direction
const MAX_PAGES = 95;
const DELAY_MS = 10; // 10ms delay for fast scraping

// Helper function to fetch a page using fetch
async function fetchPage(page) {
	// sort=ta (time ascending) gets oldest results, set td for newest
	const url = `${BASE_URL}?page=${page}&sort=td&results=items`;
	const res = await fetch(url, {
		headers: {
			"user-agent": "Mozilla/5.0 (compatible; price-predictor/1.0)",
		},
	});
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}: ${await res.text()}`);
	}
	try {
		return await res.json();
	} catch (e) {
		throw new Error(`Failed to parse JSON: ${e.message}`);
	}
}

// Helper function to delay execution
function delay(ms) {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

// Worker function to fetch a range of pages
async function scrapeShard(startPage, endPage) {
	const shardItems = [];
	for (let page = startPage; page <= endPage; page++) {
		try {
			const response = await fetchPage(page);
			if (response.items && response.items.length > 0) {
				shardItems.push(...response.items);
				await delay(DELAY_MS);
			} else {
				break;
			}
		} catch (error) {
			// Retry once
			await delay(1000);
			try {
				const response = await fetchPage(page);
				if (response.items && response.items.length > 0) {
					shardItems.push(...response.items);
					await delay(DELAY_MS);
				} else {
					break;
				}
			} catch (retryError) {
				break;
			}
		}
	}
	return shardItems;
}

async function scrapePages(maxPages) {
	// Parallel scraping using async workers
	const NUM_WORKERS = 8; // You can adjust this for more/less parallelism
	const startPage = 1;
	const pagesPerWorker = Math.ceil((maxPages - startPage + 1) / NUM_WORKERS);
	const workers = [];

	for (let i = 0; i < NUM_WORKERS; i++) {
		const workerStart = startPage + i * pagesPerWorker;
		const workerEnd = Math.min(workerStart + pagesPerWorker - 1, maxPages);
		if (workerStart <= maxPages) {
			workers.push(scrapeShard(workerStart, workerEnd));
		}
	}

	console.log(`Starting parallel scrape with ${NUM_WORKERS} workers...`);
	const startTime = Date.now();
	const results = await Promise.all(workers);
	const allItems = results.flat();

	const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
	console.log(`Scraping complete in ${elapsed}s. Total items: ${allItems.length}`);
	return allItems;
}

async function main() {
	try {
		const items = await scrapePages(MAX_PAGES);
		const filteredItems = items.map((item) => ({
			id: item.id,
			url: item.url,
			title: item.title,
			subtitle: item.subtitle,
		}));

		console.log(`\n=== Scrape Complete ===`);
		console.log(`Total items scraped: ${filteredItems.length}`);
		console.log(`Pages fetched: ${Math.ceil(filteredItems.length / 32)}`);

		// Save to file
		await Bun.write(OUTPUT_FILE, JSON.stringify(filteredItems, null, 2));
		console.log(`Data saved to ${OUTPUT_FILE}`);

		// Print some statistics
		if (filteredItems.length > 0) {
			console.log("\nSample item (first):");
			console.log(JSON.stringify(filteredItems[0], null, 2));
		}
	} catch (error) {
		console.error("Fatal error:", error);
		process.exit(1);
	}
}

// Run the scraper if this is the main module
if (import.meta.main) {
	main();
}
