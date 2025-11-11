const got = require('got').default;
const cheerio = require('cheerio');

const TIMEOUT = 15000;

async function fetchHTML(url) {
  try {
    const response = await got(url, {
      timeout: { request: 15000 },
      retry: { limit: 2 },
      http2: false,
      headers: {
        'user-agent': 'Mozilla/5.0 (compatible; price-predictor/1.0)'
      },
      hooks: {
        afterResponse: [res => {
          if (res.statusCode !== 200) {
            console.warn(`[fetchHTML] Non-200 status for ${url}: ${res.statusCode}`);
          }
          if (res.statusCode === 429) {
            console.error(`[fetchHTML] Rate limited on ${url}`);
          }
          return res;
        }]
      }
    });
    return response.body;
  } catch (error) {
    console.error(`[fetchHTML] Error fetching ${url}:`, error.message);
    throw error;
  }
}

async function scrapeListingDetails(url) {
  try {
    const html = await fetchHTML(url);
    const $ = cheerio.load(html);
    
    const data = {};

    // Title - get just the h1 text, not modal text
    data.title = $('h1.post-title').first().clone().children().remove().end().text().trim();

    // Extract year from title
    const yearMatch = data.title.match(/\b(19|20)\d{2}\b/);
    data.year = yearMatch ? parseInt(yearMatch[0]) : null;

  // Check for No Reserve using .item-tag-noreserve
  data.noReserve = $('.item-tag-noreserve').length > 0;

    // Improved mileage and transmission extraction
    data.mileage = null;
    data.mileageUnit = null;
    data.transmission = null;

    // Find Listing Details <li> items
    const listingDetailsItems = $('.essentials .item ul li');
    listingDetailsItems.each((i, el) => {
      const itemText = $(el).text().trim();

      // Mileage extraction
      // TMU (True Mileage Unknown)
      if (/TMU/i.test(itemText)) {
        data.mileage = 'TMU';
        data.mileageUnit = null;
      }
      // e.g. "1,100 Miles Shown, TMU" or "1,100 Miles Shown"
      else if (/([\d,]+)\s+Miles\s+Shown/i.test(itemText)) {
        const match = itemText.match(/([\d,]+)\s+Miles\s+Shown/i);
        if (match) {
          data.mileage = parseInt(match[1].replace(/,/g, ''));
          data.mileageUnit = 'miles';
        }
      }
      // e.g. "75k Miles", "70k Miles Shown"
      else if (/([\d]{1,3})k\s+Miles/i.test(itemText)) {
        const match = itemText.match(/([\d]{1,3})k\s+Miles/i);
        if (match) {
          data.mileage = parseInt(match[1]) * 1000;
          data.mileageUnit = 'miles';
        }
      }
      // e.g. "72k Kilometers (~45k Miles) Shown"
      else if (/([\d]{1,3})k\s+Kilometers\s*\(~?([\d]{1,3})k?\s*Miles\)/i.test(itemText)) {
        const match = itemText.match(/([\d]{1,3})k\s+Kilometers\s*\(~?([\d]{1,3})k?\s*Miles\)/i);
        if (match) {
          data.mileage = parseInt(match[2]) * 1000;
          data.mileageUnit = 'miles';
        }
      }
      // e.g. "72k Kilometers"
      else if (/([\d]{1,3})k\s+Kilometers/i.test(itemText)) {
        const match = itemText.match(/([\d]{1,3})k\s+Kilometers/i);
        if (match) {
          data.mileage = parseInt(match[1]) * 1000;
          data.mileageUnit = 'kilometers';
        }
      }
      // e.g. "1100 Kilometers"
      else if (/([\d,]+)\s+Kilometers/i.test(itemText)) {
        const match = itemText.match(/([\d,]+)\s+Kilometers/i);
        if (match) {
          data.mileage = parseInt(match[1].replace(/,/g, ''));
          data.mileageUnit = 'kilometers';
        }
      }
      // e.g. "1100 Miles"
      else if (/([\d,]+)\s+Miles/i.test(itemText)) {
        const match = itemText.match(/([\d,]+)\s+Miles/i);
        if (match) {
          data.mileage = parseInt(match[1].replace(/,/g, ''));
          data.mileageUnit = 'miles';
        }
      }

      // Transmission extraction
      if (/Speed Manual/i.test(itemText) || /Manual Trans/.test(itemText)) {
        data.transmission = 'Manual';
      } else if (/-Speed Automatic/i.test(itemText) || /Dual-Clutch/.test(itemText)) {
        data.transmission = 'Automatic';
      }
    });

    // Fallback: if transmission not found, check if title includes "Speed"
    if (!data.transmission && data.title) {
      if (data.title.includes('Speed')) {
        data.transmission = 'Manual';
      }
    }

    // Get price, status, bids, comments, and date from listing-stats table
    data.price = null;
    data.currency = null;
    data.status = null;
    data.commentCount = 0;
    data.bidCount = 0;
    data.saleDate = null;
    data.auctionYear = null;
    
    $('.listing-stats tr').each((i, row) => {
      const label = $(row).find('.listing-stats-label').text().trim();
      const value = $(row).find('.listing-stats-value');
      
      if (!label || !value.length) return;
      
      const valueText = value.text();
      
      // Price and status
      if (label === 'Winning Bid' || label === 'High Bid') {
        // Extract currency and price
        const usdMatch = valueText.match(/USD\s*\$?([\d,]+)/);
        const eurMatch = valueText.match(/EUR\s*€([\d,]+)/);
        
        if (usdMatch) {
          data.price = parseInt(usdMatch[1].replace(/,/g, ''));
          data.currency = 'USD';
        } else if (eurMatch) {
          data.price = parseInt(eurMatch[1].replace(/,/g, ''));
          data.currency = 'EUR';
        }
        
        // Determine status
        if (label === 'Winning Bid') {
          data.status = 'sold';
        } else if (valueText.includes('Reserve Not Met')) {
          data.status = 'reserve_not_met';
        } else {
          data.status = 'high_bid';
        }
      }
      
      // Bid count
      if (label === 'Bids') {
        data.bidCount = parseInt(valueText.trim()) || 0;
      }
      
      // Auction end date - extract Unix timestamp from data-ends attribute
      if (label === 'Auction Ended') {
        const span = value.find('span[data-ends]');
        if (span.length) {
          const timestamp = span.attr('data-ends');
          if (timestamp) {
            // Convert Unix timestamp to date
            const date = new Date(parseInt(timestamp) * 1000);
            data.saleDate = date.toISOString().split('T')[0]; // YYYY-MM-DD format
            data.auctionYear = date.getFullYear();
          }
        }
      }
    });

    // Get comment count from comments section
    const commentHeader = $('.comments-title').text();
    const commentMatch = commentHeader.match(/(\d+)\s+[Cc]omment/);
    data.commentCount = commentMatch ? parseInt(commentMatch[1]) : 0;

    // Get location from essentials <strong>Location</strong>
    data.location = null;
    $('.essentials strong').each((i, el) => {
      if ($(el).text() === 'Location') {
        const locationLink = $(el).next('a');
        if (locationLink.length) {
          data.location = locationLink.text().trim();
        }
      }
    });

    // Get seller type from essentials <strong>Private Party or Dealer</strong>
    data.sellerType = null;
    $('.essentials .item.additional').each((i, item) => {
      const text = $(item).text();
      if (text.includes('Private Party or Dealer')) {
        if (text.includes(': Dealer')) {
          data.sellerType = 'dealer';
        } else if (text.includes(': Private Party')) {
          data.sellerType = 'private';
        }
      }
    });

    // Get make/model from column-groups section
    let make = '';
    let model = '';
    
    $('.column-groups .group-item').each((i, item) => {
      const label = $(item).find('.group-title-label').text().trim();
      
      if (label === 'Make') {
        const button = $(item).find('.group-title');
        make = button.text().replace('Make', '').replace(/\s*View all listings.*/, '').trim();
      } else if (label === 'Model') {
        const button = $(item).find('.group-title');
        model = button.text().replace('Model', '').replace(/\s*View all listings.*/, '').trim();
      }
    });
    
    // Combine make and model
    if (make && model) {
      data.makeModel = `${make} ${model}`;
    } else if (make) {
      data.makeModel = make;
    } else {
      // Fallback: extract from title
      let makeModel = data.title
        .replace(/\b(19|20)\d{2}\b/, '') // Remove year
        .replace(/\d+k-Mile/i, '') // Remove mileage
        .replace(/No Reserve:?\s*/i, '') // Remove "No Reserve"
        .trim();
      data.makeModel = makeModel;
    }

    return data;

  } catch (error) {
    console.error(`Error scraping ${url}:`, error.message);
    return null;
  }
}

async function main() {
  const testUrl = process.argv[2] || 'https://bringatrailer.com/listing/2002-pontiac-firebird-trans-am-coupe-69/';
  
  console.log(`\nScraping: ${testUrl}\n`);
  const details = await scrapeListingDetails(testUrl);
  
  if (details) {
    console.log('\n--- Parameter Check ---');
    console.log(`✓ Title: ${details.title ? 'Found' : 'Missing'}`);
    console.log(`✓ Year: ${details.year ? details.year : 'Missing'}`);
    console.log(`✓ Make/Model: ${details.makeModel ? 'Found' : 'Missing'}`);
    console.log(`✓ Mileage: ${details.mileage ? details.mileage.toLocaleString() : 'Missing'}`);
    console.log(`✓ Price: ${details.price ? '$' + parseInt(details.price).toLocaleString() : 'Missing'}`);
    console.log(`✓ Status: ${details.status || 'Missing'}`);
    console.log(`✓ Sale Date: ${details.saleDate || 'Missing'}`);
    console.log(`✓ Auction Year: ${details.auctionYear || 'Missing'}`);
    console.log(`✓ Comment Count: ${details.commentCount || 0}`);
    console.log(`✓ Bid Count: ${details.bidCount || 0}`);
    console.log(`✓ No Reserve: ${details.noReserve ? 'Yes' : 'No'}`);
    console.log(`✓ Location: ${details.location || 'Missing'}`);
    console.log(`✓ Seller Type: ${details.sellerType || 'Unknown'}`);
    console.log(`✓ Transmission: ${details.transmission || 'Missing'}`);
  }
}

// Run if called directly
if (require.main === module) {
  main();
}

module.exports = { scrapeListingDetails };
