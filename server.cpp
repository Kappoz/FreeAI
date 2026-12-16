// Small, dependency-free Linux inference server for the exported Asteria model.
#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <chrono>
#include <netinet/in.h>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

struct Layer { std::vector<float> n1w,n1b,qkvw,qkvb,outw,outb,n2w,n2b,ff1w,ff1b,ff2w,ff2b; };
struct Model {
  uint32_t vocab=0, block=0, d=0, heads=0, count=0;
  std::vector<unsigned char> chars;
  std::vector<float> token,pos,normw,normb;
  std::vector<Layer> layers;
  std::map<unsigned char,int> ids;
  template<class T> void read(std::ifstream& f,std::vector<T>& v,size_t n) { v.resize(n); f.read(reinterpret_cast<char*>(v.data()),sizeof(T)*n); if(!f) throw std::runtime_error("Truncated model weights"); }
  void load(const std::string& path) {
    std::ifstream f(path,std::ios::binary); if(!f) throw std::runtime_error("Cannot open model file: "+path);
    char magic[8]; uint32_t dims[6]; f.read(magic,8); f.read(reinterpret_cast<char*>(dims),sizeof(dims));
    if(!f || std::memcmp(magic,"FREAI001",8)!=0 || dims[5]!=1) throw std::runtime_error("Invalid model file");
    vocab=dims[0]; block=dims[1]; d=dims[2]; heads=dims[3]; count=dims[4];
    if(!vocab||!block||!d||!heads||d%heads||count>16||vocab>512||d>512||block>2048) throw std::runtime_error("Model dimensions exceed this server's limits");
    chars.resize(vocab); f.read(reinterpret_cast<char*>(chars.data()),vocab); if(!f) throw std::runtime_error("Truncated vocabulary");
    for(size_t i=0;i<chars.size();++i) ids[chars[i]]=static_cast<int>(i);
    read(f,token,(size_t)vocab*d); read(f,pos,(size_t)block*d);
    layers.resize(count);
    for(auto& L:layers) {
      read(f,L.n1w,d); read(f,L.n1b,d); read(f,L.qkvw,(size_t)3*d*d); read(f,L.qkvb,3*d);
      read(f,L.outw,(size_t)d*d); read(f,L.outb,d); read(f,L.n2w,d); read(f,L.n2b,d);
      read(f,L.ff1w,(size_t)4*d*d); read(f,L.ff1b,4*d); read(f,L.ff2w,(size_t)d*4*d); read(f,L.ff2b,d);
    }
    read(f,normw,d); read(f,normb,d);
    std::cerr<<"Loaded Asteria model: "<<vocab<<" chars, "<<count<<" layers, "<<d<<" wide\n";
  }
  static void linear(const std::vector<float>& x,size_t n,size_t in,const std::vector<float>& w,const std::vector<float>& b,size_t out,std::vector<float>& y) {
    y.assign(n*out,0);
    for(size_t r=0;r<n;++r) for(size_t o=0;o<out;++o) {
      float s=b[o]; const float* wr=&w[o*in]; const float* xr=&x[r*in];
      for(size_t i=0;i<in;++i) s+=wr[i]*xr[i]; y[r*out+o]=s;
    }
  }
  void layernorm(const std::vector<float>& x,size_t n,const std::vector<float>& w,const std::vector<float>& b,std::vector<float>& y) const {
    y.resize(n*d);
    for(size_t r=0;r<n;++r) {
      const float* a=&x[r*d]; float mean=0; for(size_t j=0;j<d;++j) mean+=a[j]; mean/=d;
      float var=0; for(size_t j=0;j<d;++j){float z=a[j]-mean;var+=z*z;} var/=d; float inv=1.f/std::sqrt(var+1e-5f);
      for(size_t j=0;j<d;++j)y[r*d+j]=(a[j]-mean)*inv*w[j]+b[j];
    }
  }
  std::vector<float> forward(const std::vector<int>& ids_in) const {
    size_t n=ids_in.size(); std::vector<float> x(n*d);
    for(size_t t=0;t<n;++t) for(size_t j=0;j<d;++j)x[t*d+j]=token[(size_t)ids_in[t]*d+j]+pos[t*d+j];
    for(const auto& L:layers) {
      std::vector<float> z,qkv,ctx(n*d,0),attn;
      layernorm(x,n,L.n1w,L.n1b,z); linear(z,n,d,L.qkvw,L.qkvb,3*d,qkv);
      const size_t hd=d/heads; std::vector<float> scores(n);
      for(size_t t=0;t<n;++t) for(size_t h=0;h<heads;++h) {
        float maxv=-1e30f;
        for(size_t s=0;s<=t;++s){float dot=0; for(size_t j=0;j<hd;++j)dot+=qkv[t*3*d+h*hd+j]*qkv[s*3*d+d+h*hd+j]; scores[s]=dot/std::sqrt((float)hd); maxv=std::max(maxv,scores[s]);}
        float total=0; for(size_t s=0;s<=t;++s){scores[s]=std::exp(scores[s]-maxv);total+=scores[s];}
        for(size_t j=0;j<hd;++j){float v=0;for(size_t s=0;s<=t;++s)v+=(scores[s]/total)*qkv[s*3*d+2*d+h*hd+j];ctx[t*d+h*hd+j]=v;}
      }
      linear(ctx,n,d,L.outw,L.outb,d,attn); for(size_t i=0;i<x.size();++i)x[i]+=attn[i];
      layernorm(x,n,L.n2w,L.n2b,z); std::vector<float> hidden,ff;
      linear(z,n,d,L.ff1w,L.ff1b,4*d,hidden);
      for(float& a:hidden){float y=0.7978845608f*(a+0.044715f*a*a*a);a=0.5f*a*(1.f+std::tanh(y));}
      linear(hidden,n,4*d,L.ff2w,L.ff2b,d,ff); for(size_t i=0;i<x.size();++i)x[i]+=ff[i];
    }
    std::vector<float> z; layernorm(x,n,normw,normb,z); std::vector<float> logits(vocab,0);
    for(size_t v=0;v<vocab;++v)for(size_t j=0;j<d;++j)logits[v]+=token[v*d+j]*z[(n-1)*d+j];
    return logits;
  }
  std::string generate(const std::string& prompt,size_t max_new=2048,bool allow_code=true) const {
    std::vector<int> seq; seq.reserve(block+max_new);
    for(unsigned char c:prompt){auto it=ids.find(c);seq.push_back(it==ids.end()?ids.at(' '):it->second);}
    if(seq.empty())seq.push_back(ids.at(' '));
    if(seq.size()>block)seq.erase(seq.begin(),seq.end()-block);
    std::mt19937 rng(std::random_device{}()); std::string output;
    for(size_t step=0;step<max_new;++step) {
      std::vector<int> window(seq.end()-std::min(seq.size(),(size_t)block),seq.end()); auto logits=forward(window);
      const float temperature=0.65f; std::vector<size_t> order; order.reserve(vocab);
      const std::string blocked="`{}[];<>_#=";
      const std::vector<std::string> code_words={"public","private","protected","static","void","class","interface","implements","extends","function","const","let","var","def","import","package","namespace","console","print","system","string","boolean","execute"};
      std::string lower=output;std::transform(lower.begin(),lower.end(),lower.begin(),[](unsigned char c){return (char)std::tolower(c);});
      std::vector<unsigned char> word_end_blocked(vocab,0);
      if(!allow_code)for(const auto& word:code_words){std::string prefix=word.substr(0,word.size()-1);if(lower.size()>=prefix.size()&&lower.compare(lower.size()-prefix.size(),prefix.size(),prefix)==0){size_t start=lower.size()-prefix.size();if(start==0||!std::isalnum((unsigned char)lower[start-1])){auto it=ids.find((unsigned char)word.back());if(it!=ids.end())word_end_blocked[it->second]=1;}}}
      for(size_t i=0;i<vocab;++i)if(allow_code||(blocked.find((char)chars[i])==std::string::npos&&!word_end_blocked[i]))order.push_back(i);
      if(order.empty())throw std::runtime_error("No plain-text characters are available in this model.");
      size_t k=std::min((size_t)20,order.size()); std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](size_t a,size_t b){return logits[a]>logits[b];});
      float top=logits[order[0]]/temperature,total=0; std::vector<double> weights(k);
      for(size_t i=0;i<k;++i){weights[i]=std::exp((logits[order[i]]/temperature)-top);total+=weights[i];}
      std::uniform_real_distribution<double> pick(0,total); double r=pick(rng); size_t chosen=order[0];
      for(size_t i=0;i<k;++i){r-=weights[i];if(r<=0){chosen=order[i];break;}}
      unsigned char c=chars[chosen]; output.push_back((char)c); seq.push_back((int)chosen);
      if(output.size()>=10&&(output.find("\nENDOFANSWER")!=std::string::npos||output.find("\nQuestion:")!=std::string::npos||output.find("\nSource:")!=std::string::npos))break;
    }
    auto cut=output.find("\nENDOFANSWER");if(cut!=std::string::npos)output.resize(cut);
    cut=output.find("\nQuestion:");if(cut!=std::string::npos)output.resize(cut);
    cut=output.find("\nSource:");if(cut!=std::string::npos)output.resize(cut);
    return output;
  }
};

static std::string json_string(const std::string& body,const std::string& key) {
  std::string needle="\""+key+"\""; size_t pos=0; std::string last;
  while((pos=body.find(needle,pos))!=std::string::npos){size_t colon=body.find(':',pos+needle.size());if(colon==std::string::npos)break;size_t q=body.find('"',colon+1);if(q==std::string::npos)break;
    std::string value;bool esc=false;size_t i=q+1;
    for(;i<body.size();++i){char c=body[i];if(esc){switch(c){case 'n':value+='\n';break;case 'r':value+='\r';break;case 't':value+='\t';break;case 'b':value+='\b';break;case 'f':value+='\f';break;default:value+=c;}esc=false;}else if(c=='\\')esc=true;else if(c=='"')break;else value+=c;}
    if(i<body.size())last=value;pos=i+1;
  } return last;
}
static std::string escape_json(const std::string& s){std::string o;for(unsigned char c:s){if(c=='"'||c=='\\'){o+='\\';o+=(char)c;}else if(c=='\n')o+="\\n";else if(c=='\r')o+="\\r";else if(c=='\t')o+="\\t";else if(c<32)o+=' ';else o+=(char)c;}return o;}
using CodeExample=std::pair<std::string,std::string>;
static std::vector<CodeExample> load_code_examples(const std::string& path){std::vector<CodeExample> examples;std::ifstream file(path);std::string line;while(std::getline(file,line)){size_t split=line.find('\t');if(split!=std::string::npos)examples.emplace_back(line.substr(0,split),line.substr(split+1));}return examples;}
static std::set<std::string> code_words(const std::string& text){static const std::set<std::string> stop={"a","an","and","are","as","at","be","build","can","code","create","do","for","from","function","give","help","how","i","implement","in","into","make","me","of","on","or","please","program","show","the","to","use","using","write"};std::set<std::string> words;std::string word;for(unsigned char c:text){if(std::isalnum(c)||c=='+'||c=='#'||c=='.')word+=(char)std::tolower(c);else if(!word.empty()){if(word.size()>1&&!stop.count(word))words.insert(word);word.clear();}}if(word.size()>1&&!stop.count(word))words.insert(word);return words;}
static CodeExample retrieve_code_example(const std::string& question,const std::vector<CodeExample>& examples){if(examples.empty())return {};auto wanted=code_words(question);if(wanted.empty())return examples.front();const CodeExample* best=nullptr;size_t best_score=0;for(const auto& example:examples){auto terms=code_words(example.first);size_t overlap=0;for(const auto& term:terms)if(wanted.count(term))++overlap;if(overlap>best_score){best=&example;best_score=overlap;}}return best?*best:examples.front();}
static std::string coding_prompt(const std::string& question,const CodeExample& example,size_t block){if(example.first.empty())return "Question: "+question+"\nAnswer:";const std::string qp="Question: ",ap="\nAnswer: ",nq="\nQuestion: ",suffix="\nAnswer:";size_t available=block>qp.size()+ap.size()+nq.size()+suffix.size()?block-qp.size()-ap.size()-nq.size()-suffix.size():0;size_t qb=std::min(example.first.size(),std::min((size_t)20,available/5));size_t ab=std::min(example.second.size(),std::min((size_t)36,available/3));size_t ub=std::max((size_t)1,available-qb-ab);std::string prompt=qp+example.first.substr(0,qb)+ap+example.second.substr(0,ab)+nq+question.substr(question.size()>ub?question.size()-ub:0)+suffix;if(prompt.size()>block)prompt.erase(0,prompt.size()-block);return prompt;}
static bool has_word(const std::string& text,const std::string& word){size_t pos=0;while((pos=text.find(word,pos))!=std::string::npos){bool left=pos==0||!std::isalnum((unsigned char)text[pos-1]);size_t end=pos+word.size();bool right=end==text.size()||!std::isalnum((unsigned char)text[end]);if(left&&right)return true;pos=end;}return false;}
static bool is_coding_request(const std::string& input){std::string text=input;std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return (char)std::tolower(c);});
  if(text.find("print statement")!=std::string::npos||text.find("print statment")!=std::string::npos||text.find("print(")!=std::string::npos)return true;
  for(const std::string& word:std::vector<std::string>{"code","coding","program","programming","script","function","method","class","algorithm","debug","bug","syntax","compile","python","javascript","typescript","java","rust","golang","sql","html","css","api","terminal","cli","compiler","variable","loop","software"})if(has_word(text,word))return true;
  if(text.find("c++")!=std::string::npos||text.find("c#")!=std::string::npos||text.find("code me")!=std::string::npos)return true;
  const std::vector<std::string> verbs={"make","write","build","create","generate","fix","implement"};
  const std::vector<std::string> targets={"app","website","webpage","game","bot","program","script","function","class","code"};
  for(const auto& verb:verbs){size_t start=text.find(verb);if(start==std::string::npos)continue;std::string tail=text.substr(start+verb.size(),60);for(const auto& target:targets)if(has_word(tail,target))return true;}
  return false;
}
static std::string read_body(int fd,std::string& req){char buf[4096];size_t header_end=std::string::npos;size_t wanted=0;
  while(true){header_end=req.find("\r\n\r\n");if(header_end!=std::string::npos){size_t p=req.find("Content-Length:");if(p==std::string::npos)p=req.find("content-length:");if(p!=std::string::npos){p=req.find(':',p)+1;while(p<req.size()&&req[p]==' ')++p;wanted=std::strtoul(req.c_str()+p,nullptr,10);}if(req.size()>=header_end+4+wanted)break;}
    int n=recv(fd,buf,sizeof(buf),0);if(n<=0)break;req.append(buf,n);if(req.size()>100000)break;
  }
  return header_end==std::string::npos?"":req.substr(header_end+4,wanted);
}
static void respond(int fd,int code,const std::string& body,const std::string& origin,bool preflight=false){
  std::string status=code==200?"OK":code==204?"No Content":code==400?"Bad Request":code==429?"Too Many Requests":code==404?"Not Found":"Service Unavailable";
  std::ostringstream h;h<<"HTTP/1.1 "<<code<<" "<<status<<"\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\n";
  if(origin=="https://kappoz.github.io")h<<"Access-Control-Allow-Origin: https://kappoz.github.io\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nVary: Origin\r\n";
  h<<"Content-Length: "<<(preflight?0:body.size())<<"\r\n\r\n";std::string out=h.str()+(preflight?"":body);send(fd,out.data(),out.size(),0);
}
int main(){
  try {
    Model model;const char* model_path=std::getenv("FREEAI_MODEL");model.load(model_path?model_path:"data/model.bin");auto coding_examples=load_code_examples("api/coding-examples.tsv");
    int port=8080;if(const char* p=std::getenv("FREEAI_PORT"))port=std::atoi(p);
    int s=socket(AF_INET,SOCK_STREAM,0);if(s<0)throw std::runtime_error("Could not create server socket");int yes=1;setsockopt(s,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=INADDR_ANY;addr.sin_port=htons(port);
    if(bind(s,(sockaddr*)&addr,sizeof(addr))<0||listen(s,16)<0)throw std::runtime_error("Could not bind or listen on the selected port");
    std::cout<<"Asteria model API listening on port "<<port<<"\n";
    auto last_request=std::chrono::steady_clock::now()-std::chrono::seconds(2);
    while(true){int fd=accept(s,nullptr,nullptr);if(fd<0)continue;std::string req;std::string body=read_body(fd,req);size_t e=req.find("\r\n");std::string first=req.substr(0,e);size_t o=req.find("\r\nOrigin:");std::string origin;if(o!=std::string::npos){size_t a=o+9,b=req.find("\r\n",a);origin=req.substr(a,b-a);while(!origin.empty()&&origin[0]==' ')origin.erase(0,1);}
      if(first.rfind("OPTIONS ",0)==0){respond(fd,204,"",origin,true);close(fd);continue;}
      if(first.rfind("GET /api/status",0)==0){respond(fd,200,"{\"ok\":true,\"ready\":true,\"model\":\"Asteria scratch GPT\"}",origin);close(fd);continue;}
      auto now=std::chrono::steady_clock::now();if(now-last_request<std::chrono::milliseconds(750)){respond(fd,429,"{\"error\":\"Please wait a moment before sending another message.\"}",origin);close(fd);continue;}last_request=now;
      if(first.rfind("POST /api/learn",0)==0){std::string title=json_string(body,"title"),text=json_string(body,"text"),source=json_string(body,"source");
        if(text.empty()||text.size()>3000){respond(fd,400,"{\"error\":\"The learning excerpt is empty or too long.\"}",origin);close(fd);continue;}
        std::ifstream existing("data/learned.txt",std::ios::binary|std::ios::ate);if(existing&&existing.tellg()>500000){respond(fd,400,"{\"error\":\"The local learning collection is full.\"}",origin);close(fd);continue;}
        std::ofstream learned("data/learned.txt",std::ios::app);learned<<"Title: "<<title<<"\n"<<text<<"\nSource: "<<source<<"\n---\n";learned.close();
        respond(fd,200,"{\"reply\":\"Saved this page to the VPS learning collection.\"}",origin);close(fd);continue;}
      if(first.rfind("POST /api/chat",0)==0){std::string text=json_string(body,"content");if(text.empty()){respond(fd,400,"{\"error\":\"Write a message first.\"}",origin);close(fd);continue;}
        std::string context=json_string(body,"context");
        if(context.empty()){std::ifstream learned("data/learned.txt",std::ios::binary|std::ios::ate);if(learned){size_t size=(size_t)learned.tellg();size_t take=std::min((size_t)1000,size);learned.seekg(size-take);context.resize(take);learned.read(&context[0],take);}}
        if(context.size()>48)context=context.substr(context.size()-48);
        bool coding=is_coding_request(text);std::string prompt=(context.empty()?"":"Context: "+context+"\n")+"Question: "+text+"\nAnswer:";if(coding)prompt=coding_prompt(text,retrieve_code_example(text,coding_examples),model.block);std::string answer=model.generate(prompt,2048,coding);
        respond(fd,200,"{\"reply\":\""+escape_json(answer)+"\"}",origin);close(fd);continue;}
      respond(fd,404,"{\"error\":\"Not found\"}",origin);close(fd);
    }
  } catch(const std::exception& e){std::cerr<<"Asteria server: "<<e.what()<<"\n";return 1;}
}
