const fs = require('fs');
const { default: pLimit } = require('p-limit');
const { scrapeListingDetails } = require('./detail-scraper');

const INPUT_FILE = 'shards/old_auction_data_10k.json';
const OUTPUT_FILE = 'results/old_auction_results_10k.json';
const CONCURRENT_WORKERS = 20;
const DELAY_MS = 50; // Small delay between requests

// Helper function to delay execution
function delay(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function scrapeWithDelay(url, index, total) {
  await delay(DELAY_MS * (index % CONCURRENT_WORKERS)); // Stagger the workers
  const details = await scrapeListingDetails(url);
  return details;
}

async function main() {
  console.log('=== BringATrailer Detailed Data Scraper ===\n');
  
  // Load URLs from the 10k dataset
  console.log(`Reading ${INPUT_FILE}...`);
  const auctionData = JSON.parse(fs.readFileSync(INPUT_FILE, 'utf8'));
  console.log(`Loaded ${auctionData.length} items to scrape\n`);
  console.log(`Using ${CONCURRENT_WORKERS} concurrent workers`);
  console.log(`Delay: ${DELAY_MS}ms between requests\n`);

  // Helper to parse price, currency, status, and sale date from subtitle
  function parseSubtitle(subtitle) {
    let price = null;
    let currency = null;
    let status = null;
    let saleDate = null;
    if (subtitle) {
      // Sold for USD $25,250  on 4/27/18
      const soldMatch = subtitle.match(/Sold for (USD|EUR) [\$€]([\d,]+)(?:\s+on\s+(\d{1,2}\/\d{1,2}\/\d{2,4}))?/);
      // Bid to USD $15,500  on 4/27/18
      const bidMatch = subtitle.match(/Bid to (USD|EUR) [\$€]([\d,]+)(?:\s+on\s+(\d{1,2}\/\d{1,2}\/\d{2,4}))?/);
      // Auction closed  on 4/27/18
      const closedMatch = subtitle.match(/Auction closed\s+on\s+(\d{1,2}\/\d{1,2}\/\d{2,4})/);

      if (soldMatch) {
        currency = soldMatch[1];
        price = Number(soldMatch[2].replace(/,/g, ''));
        status = 'sold';
        if (soldMatch[3]) {
          saleDate = soldMatch[3];
        }
      } else if (bidMatch) {
        currency = bidMatch[1];
        price = Number(bidMatch[2].replace(/,/g, ''));
        status = 'reserve_not_met';
        if (bidMatch[3]) {
          saleDate = bidMatch[3];
        }
      } else if (closedMatch) {
        status = 'closed';
        saleDate = closedMatch[1];
      }

      // Format saleDate to YYYY-MM-DD if found
      if (saleDate) {
        const parts = saleDate.split('/');
        let year = parts[2];
        if (year.length === 2) {
          year = parseInt(year) > 50 ? '19' + year : '20' + year;
        }
        saleDate = `${year}-${parts[0].padStart(2, '0')}-${parts[1].padStart(2, '0')}`;
      }
    }
    return { price, currency, status, saleDate };
  }

  // Set up concurrency limiter
  const limit = pLimit(CONCURRENT_WORKERS);

  const detailedData = [];
  const errors = [];
  let completed = 0;
  const startTime = Date.now();

  // Create progress update function
  const updateProgress = () => {
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    const rate = (completed / (Date.now() - startTime) * 1000).toFixed(2);
    const eta = ((auctionData.length - completed) / rate).toFixed(0);
    process.stdout.write(`\rProgress: ${completed}/${auctionData.length} (${(completed/auctionData.length*100).toFixed(1)}%) - ${rate} items/sec - ETA: ${eta}s     `);
  };

  // Start scraping with concurrency control
  const promises = auctionData.map((item, index) =>
    limit(async () => {
      try {
        const { price, currency, status, saleDate } = parseSubtitle(item.subtitle);
        const details = await scrapeWithDelay(item.url, index, auctionData.length);
        if (details) {
          detailedData.push({
            url: item.url,
            ...details,
            price,
            currency,
            status,
            saleDate
          });
        } else {
          errors.push({ url: item.url, error: 'No data returned' });
        }
      } catch (error) {
        errors.push({ url: item.url, error: error.message });
      }

      completed++;
      if (completed % 10 === 0 || completed === auctionData.length) {
        updateProgress();
      }
    })
  );

  // Wait for all to complete
  await Promise.all(promises);

  const totalTime = ((Date.now() - startTime) / 1000).toFixed(1);

  console.log('\n\n=== Scraping Complete ===');
  console.log(`Total items scraped: ${detailedData.length}`);
  console.log(`Errors: ${errors.length}`);
  console.log(`Total time: ${totalTime}s`);
  console.log(`Average rate: ${(detailedData.length / totalTime).toFixed(2)} items/sec`);

  // Save detailed data
  console.log(`\nSaving to ${OUTPUT_FILE}...`);
  fs.writeFileSync(OUTPUT_FILE, JSON.stringify(detailedData, null, 2));
  console.log('✓ Data saved');

  // Save errors if any
  if (errors.length > 0) {
    const errorFile = 'scraping_errors.json';
    fs.writeFileSync(errorFile, JSON.stringify(errors, null, 2));
    console.log(`✓ Errors saved to ${errorFile}`);
  }

  // Print sample
  if (detailedData.length > 0) {
    console.log('\n=== Sample Record ===');
    console.log(JSON.stringify(detailedData[0], null, 2));
  }

  // Print statistics
  console.log('\n=== Data Statistics ===');
  const stats = {
    totalRecords: detailedData.length,
    withMileage: detailedData.filter(d => d.mileage !== null).length,
    withPrice: detailedData.filter(d => d.price !== null).length,
    withTransmission: detailedData.filter(d => d.transmission !== null).length,
    statusSold: detailedData.filter(d => d.status === 'sold').length,
    statusReserveNotMet: detailedData.filter(d => d.status === 'reserve_not_met').length,
    sellerTypePrivate: detailedData.filter(d => d.sellerType === 'private').length,
    sellerTypeDealer: detailedData.filter(d => d.sellerType === 'dealer').length,
  };

  console.log(`Total Records: ${stats.totalRecords}`);
  console.log(`With Mileage: ${stats.withMileage} (${(stats.withMileage/stats.totalRecords*100).toFixed(1)}%)`);
  console.log(`With Price: ${stats.withPrice} (${(stats.withPrice/stats.totalRecords*100).toFixed(1)}%)`);
  console.log(`With Transmission: ${stats.withTransmission} (${(stats.withTransmission/stats.totalRecords*100).toFixed(1)}%)`);
  console.log(`Sold: ${stats.statusSold}`);
  console.log(`Reserve Not Met: ${stats.statusReserveNotMet}`);
  console.log(`Private Sellers: ${stats.sellerTypePrivate}`);
  console.log(`Dealer Sellers: ${stats.sellerTypeDealer}`);

  console.log('\n✓ Pipeline complete!');
}

// Run the pipeline
if (require.main === module) {
  main().catch(error => {
    console.error('Fatal error:', error);
    process.exit(1);
  });
}

module.exports = { main };
