const { readModel, listModels } = require('../lib/inference');

module.exports = function handler(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  try {
    const model = readModel();
    res.statusCode = 200;
    res.end(JSON.stringify({ok:true,ready:true,training:false,characters:0,model:model.name,modelId:model.id,models:listModels()}));
  } catch (error) {
    res.statusCode = 503;
    res.end(JSON.stringify({ok:false,ready:false,training:false,characters:0,model:'Asteria scratch GPT',error:'Model weights are missing.'}));
  }
};
