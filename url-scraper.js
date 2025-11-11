const https = require('https');
const fs = require('fs');

const BASE_URL = 'https://bringatrailer.com/wp-json/bringatrailer/1.0/data/keyword-filter';
const OUTPUT_FILE = 'shards/old_auction_data_10k.json';
// 320 pages * ~32 items/page = ~10k items, BaT doesn't allow higher page counts anyways
const MAX_PAGES = 320; 
const DELAY_MS = 10; // 10ms delay for fast scraping

// Helper function to make HTTPS requests
function fetchPage(page) {
  return new Promise((resolve, reject) => {
    // sort=ta (time ascending) gets oldest results, set td for newest
    const url = `${BASE_URL}?page=${page}&sort=ta&results=items`;
    
    https.get(url, (res) => {
      let data = '';
      
      res.on('data', (chunk) => {
        data += chunk;
      });
      
      res.on('end', () => {
        if (res.statusCode === 200) {
          try {
            resolve(JSON.parse(data));
          } catch (e) {
            reject(new Error(`Failed to parse JSON: ${e.message}`));
          }
        } else {
          reject(new Error(`HTTP ${res.statusCode}: ${data}`));
        }
      });
    }).on('error', reject);
  });
}

// Helper function to delay execution
function delay(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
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
    const filteredItems = items.map(item => ({
      id: item.id,
      url: item.url,
      title: item.title,
      subtitle: item.subtitle
    }));

    const endTime = Date.now();

    console.log(`\n=== Scrape Complete ===`);
    console.log(`Total items scraped: ${filteredItems.length}`);
    console.log(`Pages fetched: ${Math.ceil(filteredItems.length / 32)}`);

    // Save to file
    fs.writeFileSync(OUTPUT_FILE, JSON.stringify(filteredItems, null, 2));
    console.log(`Data saved to ${OUTPUT_FILE}`);

    // Print some statistics
    if (filteredItems.length > 0) {
      console.log('\nSample item (first):');
      console.log(JSON.stringify(filteredItems[0], null, 2));
    }
  } catch (error) {
    console.error('Fatal error:', error);
    process.exit(1);
  }
}

// Run the scraper
if (require.main === module) {
  main();
}
