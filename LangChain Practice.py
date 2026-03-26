from langchain_core.prompts import PromptTemplate
from langchain_core.llms import OpenAi
from langchain.chains import LLMChain

template = "What is the capital of the {country}"
prompt = PromptTemplate(template=template,input_variable=["country"])
llm = OpenAi(model_name="text-davinci-002",temperature=0.6)
chain = LLMChain(llm=llm,prompt=prompt)
result = chain.run("India")