
    const hash = location.hash;
    const overview = ['', '#main', '#overview', '#atlas-title'].includes(hash);
    location.replace('../' + location.search + (overview ? '#whole-dataset' : hash));
  
